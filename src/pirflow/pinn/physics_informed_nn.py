# SPDX-License-Identifier: MIT
"""Wrap flow networks with data preparation, physics losses, and training."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from .residuals import grad
from .adaptive_weighting import (
    DATA_LOSS_WEIGHT_NAMES, 
    RESIDUAL_LOSS_WEIGHT_NAMES, 
    GradientAdaptiveWeights,
)
from .losses import loss_fn, validation_loss_fn
#from .losses import loss_fn, evaluation_loss_terms
from pirflow.utils import print_loss, compute_metrics, select_device

class PhysicsInformedNN(nn.Module):
    """Combine a flow network with supervised and physical constraints."""

    # Initialize the class (Constructor)
    def __init__(
        self,
        network,
        params,
        cfd_datasets=None,
        observation_datasets=None,
        collocation_dataset=None,
    ):
        """Initialize model data, physical scales, graphs, and optimizers.

        Parameters
        ----------
        network : BaseNetwork
            MLP or GNN used to predict flow variables.
        params : dict
            PIRFlow configuration, including the problem type, equation,
            reference scales, network settings, and optimizer options.
        cfd_datasets : dict or None, optional
            Prepared CFD datasets containing ``"training"`` and
            ``"validation"`` mappings. Coordinate and flow-field keys use
            the ``"train"`` and ``"val"`` suffixes, respectively, such as
            ``"xtrain"`` and ``"rhoval"``. Forward problems require training
            data; validation is enabled when all required fields are present.
        observation_datasets : dict or None, optional
            Prepared ``"schlieren"``, ``"velocity_profiles"``, and
            ``"pressure_taps"`` datasets. Missing modalities are allowed.
            For an inverse GNN, ``train_node_indices`` maps each training
            modality, prescribed boundaries, and collocation points to rows
            of ``X_graph_train`` in the corresponding dataset's row order.
        collocation_dataset : dict or None, optional
            Mapping containing physical collocation coordinates under
            ``"xf"`` and ``"yf"``. The mapping is currently required even
            for supervised models, where both values may be ``None``.
        """
        super().__init__()

        # Device selection
        self.device = select_device(params['run'].get("device", None))
        self.device_str = str(self.device)

        # Register network as a submodule
        self.network = network
        # Move the full PINN model, including the network, 
        # to the selected device
        self.to(self.device)

        # Problem
        self.problem = params["run"]["problem"]
        # Model
        self.model = params['run']['model']
        # Equation
        self.eq = params['run']['equation']
        # Network architecture
        self.net_arch = params['network']['architecture']

        # Check network
        if self.net_arch not in ('mlp', 'gnn'):
            raise ValueError(f"Unknown network architecture type: {self.net_arch}")

        # Check model
        if self.model not in ('supervised', 'pinn'):
            raise ValueError(f"Unknown model type: {self.model}")

        if (self.problem == "inverse" and self.model == "supervised"):
            raise ValueError(
                "Inverse problems require run.model='pinn'."
            )

        # Check the equation
        if self.eq == 'euler':
            expected_out = 4
        elif self.eq == 'rans':
            expected_out = 5
        else:
            raise ValueError(f"Unknown equation type: {self.eq}")

        # Check the output layer
        if self.net_arch == 'mlp':        
            if network.layers[-1] != expected_out:
                raise ValueError(
                    f"For equation='{self.eq}', last layer must be {expected_out}, "
                    f"but got {network.layers[-1]}")

        # IO loss function
        self.io_loss = int(params['loss'].get('print_frequency', 999999))
        if self.io_loss <= 0:
            raise ValueError(f"print_frequency must be greater than zero")

        # Loss weights
        loss_weights = params['loss'].get("weights", {})
        data_weights = loss_weights.get("data", {})
        observation_weights = loss_weights.get("observations", {})
        residual_weights = loss_weights.get("residual", {})

        # Data
        self.w_rho = float(data_weights.get("rho", 1.0))
        self.w_u   = float(data_weights.get("u", 1.0))
        self.w_v   = float(data_weights.get("v", 1.0))
        self.w_p   = float(data_weights.get("p", 1.0))
        if self.eq == "euler":
            self.w_mut = 0.0
        elif self.eq == "rans":
            self.w_mut = float(data_weights.get("mut", 1.0))

        # Observation
        self.w_obs_sch = float(observation_weights.get("schlieren", 1.0))
        self.w_obs_u   = float(observation_weights.get("u", 1.0))
        self.w_obs_v   = float(observation_weights.get("v", 1.0))
        self.w_obs_p   = float(observation_weights.get("p", 1.0))
        
        # Residual
        self.w_f1  = float(residual_weights.get("f1", 1.0))
        self.w_f2  = float(residual_weights.get("f2", 1.0))
        self.w_f3  = float(residual_weights.get("f3", 1.0))
        self.w_f4  = float(residual_weights.get("f4", 1.0))

        adaptive_config = params["loss"].get("adaptive_weighting", {})
        initial_weights = {}
        for name in DATA_LOSS_WEIGHT_NAMES + RESIDUAL_LOSS_WEIGHT_NAMES:
            initial_weights[name] = getattr(self, name)

        self.adaptive_weighting = GradientAdaptiveWeights(
            config=adaptive_config, weights=initial_weights, model=self.model,
        )

        # Initialisation: 
        # Collocation points
        Xf = None
        # Loss histories
        self.ldata = []
        self.lres = []
        self.lval = []
        self.loss = []
        # Training history
        self.n_epoch = 0
        self.enable_data_dropout = False
        # Turbulent viscosity
        self.mut = None
        self.mut_scale = 1.0  

        # Physical parameters
        phys_cfg = params['physics']
        # Heat capacity ratio
        self.gamma = float(phys_cfg['gas']['gamma'])
        # Reference parameters (euler and rans)
        self.Lref    = float(phys_cfg['reference']['Lref'])
        self.rhoref = float(phys_cfg['reference']['rho'])
        self.Uref   = float(phys_cfg['reference']['U_0'])
        self.pref   = self.rhoref * self.Uref * self.Uref

        if self.eq == 'rans':
            # Universal gas constant
            self.R = float(phys_cfg['gas']['R'])
            # Prandtl number
            self.Pr = float(phys_cfg['turbulence']['Pr'])
            # Turbulent Prandtl number 
            self.Prt = float(phys_cfg['turbulence']['Prt'])
            # Molecular dynamic viscosity
            self.muref = float(phys_cfg['reference']['mu'])
            # Temperature
            self.Tref = self.Uref**2 / self.R
            # Reynolds number
            self.Re = self.rhoref * self.Uref * self.Lref / self.muref
            # Starred quatities (Sutherland's)
            self.T0star = float(phys_cfg['sutherland']['T0']) / self.Tref
            self.Sstar  = float(phys_cfg['sutherland']['S']) / self.Tref
            self.mu0star = float(phys_cfg['sutherland']['mu0']) / self.muref

        # CFD datasets
        cfd_training = cfd_validation = None

        if cfd_datasets is not None:
            cfd_training = cfd_datasets["training"]
            cfd_validation = cfd_datasets["validation"]

        # Boundary conditions for inverse problem
        boundary_inv = (
            params.get("identification", {})
                  .get("boundary_conditions", {})
                  .get("enabled", False)
        )
        self.use_inv_boundaries = (
            self.problem == "inverse" 
            and boundary_inv
        )

        # Note that self.observed_train and self.observed_val are masks 
        # Prepare observed data: training
        self.observed_train = self._prepare_cfd_observed(cfd_training)
        # Prepare observed data: validation
        self.observed_val = self._prepare_cfd_observed(cfd_validation)

        # CFD training data
        self.X_cfd = None
        if (
            (self.problem == "forward" or self.use_inv_boundaries)
            and cfd_training is not None
            and cfd_training["xtrain"] is not None
        ):
            (
                self.X_cfd,
                self.xtrain,
                self.ytrain,
                self.rhotrain,
                self.utrain,
                self.vtrain,
                self.ptrain,
                self.muttrain,
            ) = self._prepare_cfd_split(
                cfd_training,
                suffix="train",
                fit_scale=True,
            )

        # CFD validation data
        validation_fields = [
            "xval",
            "yval",
            "rhoval",
            "uval",
            "vval",
            "pval",
        ]

        if self.eq == "rans":
            validation_fields.append("mutval")

        # CFD validation flag
        self.has_cfd_validation = (
            (self.problem == "forward" or self.use_inv_boundaries)
            and cfd_validation is not None
            and all(
                cfd_validation.get(field) is not None
                and np.asarray(cfd_validation[field]).size > 0
                for field in validation_fields
            )
        )

        if self.has_cfd_validation:
            (
                _,
                self.xval,
                self.yval,
                self.rhoval,
                self.uval,
                self.vval,
                self.pval,
                self.mutval,
            ) = self._prepare_cfd_split(
                cfd_validation,
                suffix="val",
                fit_scale=False,
            )

        # Observation datasets
        self.obs_train = {}
        self.obs_val = {}
        if self.problem == "inverse":
            # Observation training data
            self.obs_train = self._prepare_observation_split(
                observation_datasets,
                subset="training",
            )

            # Observation validation data
            self.obs_val = self._prepare_observation_split(
                observation_datasets,
                subset="validation",
            )

            if not self.obs_train and not self.use_inv_boundaries:
                raise ValueError(
                    "An inverse problem requires at least one nonempty "
                    "training observation modality or boundary dataset"
                )

            observations_config = params["identification"]["observations"]
            # Schlieren
            self.schlieren_enabled = (
                observations_config["schlieren"]["enabled"]
            )
            self.schlieren_grad_type = (
                observations_config["schlieren"]["grad_type"]
            )
            # Velocity
            self.velocity_profiles_enabled = (
                observations_config["velocity_profiles"]["enabled"]
            )
            # Pressure
            self.pressure_taps_enabled = (
                observations_config["pressure_taps"]["enabled"]
            )

        # Get flag for validation of the observation data
        self.has_observation_validation = bool(self.obs_val)

        # Check if there is a validation dataset
        self.has_validation = (
            self.has_cfd_validation
            or self.has_observation_validation
        )

        # Collocation dataset
        (
            self.X_res,
            self.xf, 
            self.yf 
        ) = self._prepare_torch_collocation_data(collocation_dataset) 

        # Keep each coordinate block in target row order before assigning graph nodes.
        # Data coordinates
        training_coordinates = {}
        if self.X_cfd is not None: 
            self.n_cfd = len(self.X_cfd) 
        else: 
            self.n_cfd = 0
        
        if self.n_cfd:
            if self.use_inv_boundaries:
                group = "boundaries" # inverse 
            else:
                group = "cfd" # forward
            # training groups are used to assign graph nodes for inverse GNNs, 
            # and to compute the number of training data points for forward problems.
            training_coordinates[group] = self.X_cfd
        
        for modality, observations in self.obs_train.items():
            # X contains the training coordinates for each observation modality, 
            # in the order they were provided.
            training_coordinates[modality] = observations["X"]

        if not training_coordinates:
            raise ValueError(
                "No CFD, boundary, or observation training coordinates are available."
            )

        # Residual coordinates
        if self.X_res is not None:
            self.n_res = len(self.X_res) 
        else:
            self.n_res = 0

        if self.X_res is not None:
            training_coordinates["collocation"] = self.X_res

        # Concatenate all training coordinates into a single tensor for normalization
        self.X_all = torch.cat(tuple(training_coordinates.values()), dim=0)

        self.n_data = len(self.X_all) - self.n_res
        self.X_data = self.X_all[:self.n_data]
        self.n_obs = self.n_data - self.n_cfd

        # For inverse problems, self.X_obs contains the training coordinates 
        # for all observation modalities.
        if self.n_obs:
            self.X_obs = self.X_data[self.n_cfd:] 
        else:
            self.X_obs = None

        # Input bounds for normalization
        self.lb = self.X_all.detach().min(dim=0).values
        self.ub = self.X_all.detach().max(dim=0).values

        # GNN graph construction
        self.train_node_indices = {}
        self.data_slice = None
        self.res_slice = None
        
        if self.net_arch == "gnn":
            if self.problem == "inverse":
                # Coincident measurements and collocation points share a graph node.
                # Rows with identical coordinates receive the same index (row_to_node).
                self.X_graph_train, row_to_node = torch.unique(
                    self.X_all, dim=0, return_inverse=True
                )
                # Collocation, boundary, and observation coordinates
                group_sizes = [len(coords) for coords in training_coordinates.values()]
                # Create a mapping from each training coordinate to its corresponding 
                # graph node index.
                self.train_node_indices = dict(
                    zip(training_coordinates.keys(), row_to_node.split(group_sizes), strict=True)
                )            
            else:
                # For forward problems, the training graph contains all CFD and collocation points.
                self.X_graph_train = self.X_all
                self.n_data_graph = self.n_data
                self.data_slice = slice(0, self.n_data)
                self.res_slice = slice(self.n_data, self.n_data + self.n_res)

            # Important: build graph using the same coordinates seen by the GNN.
            # Since self.forward() normalizes before calling self.network,
            # the fixed graph should also be built from normalized coordinates.
            X_graph_train_norm = self.normalize_input(self.X_graph_train.detach())

            self.edge_index_train, self.edge_attr_train = \
                self.network.build_graph(X_graph_train_norm)

            # Forward CFD validation graph
            if self.problem == "forward" and self.has_cfd_validation:

                # X_graph_data_val
                self.X_graph_val = torch.cat([self.xval, self.yval], dim=1)
                # Normalization
                X_graph_val_norm = self.normalize_input(self.X_graph_val.detach())

                self.edge_index_val, self.edge_attr_val = \
                    self.network.build_graph(X_graph_val_norm)

            else:
                # Validation graph
                self.X_graph_val = None
                self.edge_index_val = None
                self.edge_attr_val = None

        else:
            # Training graph
            self.X_graph_train = None
            self.edge_index_train = None
            self.edge_attr_train = None
            # Validation graph
            self.X_graph_val = None
            self.edge_index_val = None
            self.edge_attr_val = None

		# Optimizers
        # Adam
        adam_cfg = params['optimizer']['adam']
        self.use_adam = adam_cfg.get('enabled', False)
        if self.use_adam:
            self.n_adam_iter = int(adam_cfg.get('iterations', 50000))
            if self.n_adam_iter <= 0:
                raise ValueError("n_adam_iter must be greater than zero")
            learning_rate_adam = float(adam_cfg.get('learning_rate', 5e-4))
            if learning_rate_adam <= 0:
                raise ValueError("learning rate must be greater than zero")        
            scheduler_size = int(adam_cfg['scheduler'].get('step_size', 10000))
            scheduler_gamma = float(adam_cfg['scheduler'].get('gamma', 0.5))
             
            # Optimizer
            self.optimizer_adam = torch.optim.Adam(network.parameters(), 
                lr=learning_rate_adam)

            # Scheduler
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer_adam, step_size=scheduler_size, gamma=scheduler_gamma)
            
        else:
            self.n_adam_iter = 0

        # LBFGS
        lbfgs_cfg = params['optimizer']['lbfgs']
        self.use_lbfgs = lbfgs_cfg.get('enabled', False)
        if self.use_lbfgs:
            self.n_lbfgs_iter = int(lbfgs_cfg.get('iterations', 1000))
            if self.n_lbfgs_iter <= 0:
                raise ValueError("n_lbfgs_iter must be greater than zero")
            max_iter_lbfgs = int(lbfgs_cfg.get('max_iter_per_step', 20))
            if max_iter_lbfgs <= 0:
                raise ValueError("max_iter_lbfgs must be greater than zero")
            learning_rate_lbfgs = float(lbfgs_cfg.get('learning_rate', 1.0))
            if learning_rate_lbfgs <= 0:
                raise ValueError("L-BFGS learning rate must be greater than zero")

            # Optimizer
            self.optimizer_lbfgs = torch.optim.LBFGS(
                network.parameters(),
                lr=learning_rate_lbfgs,
                max_iter=max_iter_lbfgs,
                history_size=50,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-7,
                tolerance_change=1e-9)
        else:
            self.n_lbfgs_iter = 0

        # Load model
        if params['run']['checkpoint']['load_model']:
            self.load_model(params['paths']['model'], 
                            params['run']['checkpoint']['name'])

        # Verbose
        self.verbose = params['run'].get("verbose", False)
        # PhysicsInformedNN setup
        if self.verbose:
            print("---------------------------------------")
            print("Physics Informed Neural Network initialized")
            print(f"  Device                         : {self.device}")
            print(f"  Learning formulation           : {self.model}")
            print(f"  Equation                       : {self.eq}")
            print(f"  Network architecture           : {self.net_arch}")
            if self.net_arch == 'mlp':
                print(f"    MLP                          : {network.layers}")
                print(f"    Activation function          : {network.activation}")
            elif self.net_arch == 'gnn':
                print(f"    Latent feature dimension     : {network.latent_dim}")  
                print(f"    Activation function          : {network.activation}")  
                print(f"    Graph neighbors per node     : {network.neighbors}")
                message_cfg = params['network']['gnn']['attributes']
                print(f"    Node boundary marker         : {message_cfg['node']['boundary_marker']}")
                print(f"    Edge squared distance        : {message_cfg['edge']['squared_distance']}")
                processor_cfg = params['network']['gnn']['processor']
                print(f"    Message-passing layers       : {processor_cfg['message_layers']}")
                print(f"    Message aggregation          : {processor_cfg['aggregation']}")
                print(f"    Residual update              : {processor_cfg['residual']}")
            print(f"  Use Adam                       : {self.use_adam}") 
            if self.use_adam:
                print(f"    Number of Adam iterations    : {self.n_adam_iter}")
                print(f"    Adam learning rate           : {learning_rate_adam}")
                print(f"    Scheduler size               : {scheduler_size}")
                print(f"    Learning Reduction rate      : {scheduler_gamma}")
            print(f"  Use L-BFGS                     : {self.use_lbfgs}")
            if self.use_lbfgs:
                print(f"    Number of L-BFGS iterations  : {self.n_lbfgs_iter}")
                print(f"    L-BFGS learning rate         : {learning_rate_lbfgs}")
                print(f"    Max iterrations for L-BFGS   : {max_iter_lbfgs}")
            if self.net_arch == 'mlp':
                if network.dropout_p > 0.0:
                    print(f"  Dropout:")
                    print(f"    Probability                  : {network.dropout_p}")
                    print(f"    Hidden layer indices         : {network.dropout_indices}")
            print(f"  Loss weights:")
            print(f"    rho                          : {self.w_rho}")
            print(f"    u                            : {self.w_u}")
            print(f"    v                            : {self.w_v}")
            print(f"    p                            : {self.w_p}")
            if self.eq == 'rans':
                print(f"    mut                          : {self.w_mut}")
            print(f"    f1                           : {self.w_f1}")
            print(f"    f2                           : {self.w_f2}")
            print(f"    f3                           : {self.w_f3}")
            print(f"    f4                           : {self.w_f4}")
            print(f"  Model I/O:")
            print(f"    Load                         : {params['run']['checkpoint']['load_model']}")
            print(f"    Save                         : {params['run']['checkpoint']['save_model']}")
            
    def forward(self, X, use_dropout=False, edge_index=None, edge_attr=None):
        """Normalize coordinates and evaluate the selected network.

        Parameters
        ----------
        X : torch.Tensor
            Input coordinates with shape ``(N, input_dim)``.
        use_dropout : bool, optional
            Whether to enable MLP dropout.
        edge_index : torch.Tensor or None, optional
            GNN receiver and sender indices.
        edge_attr : torch.Tensor or None, optional
            GNN edge attributes.

        Returns
        -------
        torch.Tensor
            Raw network output.
        """
        
        # Normalised input coordinates
        X_norm = self.normalize_input(X)

        # Note that, this is self.network.forward(...)
        if self.net_arch == 'mlp':
            return self.network(X_norm, use_dropout=use_dropout)

        if self.net_arch == 'gnn':
            if edge_index is None:
                raise ValueError("GNN forward evaluation requires edge_index.")

            if edge_attr is None:
                raise ValueError("GNN forward evaluation requires edge_attr.")

            return self.network(X_norm, edge_index, edge_attr, use_dropout=False)

        raise ValueError(f"Unknown network architecture: {self.net_arch}")

    def normalize_input(self, X):
        """Normalize each coordinate to the interval ``[-1, 1]``.

        Parameters
        ----------
        X : torch.Tensor
            Input coordinates.

        Returns
        -------
        torch.Tensor
            Normalized coordinates.
        """

        coordinate_range = self.ub - self.lb

        if torch.any(coordinate_range <= 0.0):
            raise ValueError(
                "Each input coordinate must have a nonzero range. "
                f"lb={self.lb}, ub={self.ub}")

        eps = 1e-12
        return 2.0 * (X - self.lb) / (self.ub - self.lb + eps) - 1.0

    def output_to_fields(self, out):
        """Convert raw outputs into constrained nondimensional fields.

        Parameters
        ----------
        out : torch.Tensor
            Raw network outputs.

        Returns
        -------
        tuple of torch.Tensor
            Density, velocity components, pressure, and optional RANS
            turbulent viscosity.
        """

        # Common variables
        raw_rho = out[:,0:1]
        u       = out[:,1:2]
        v       = out[:,2:3]
        raw_p   = out[:,3:4]

        # Enforce positivity of rho and p
        rho = torch.nn.functional.softplus(raw_rho) + 1e-8
        p   = torch.nn.functional.softplus(raw_p) + 1e-8

        if self.eq == 'euler':
            return rho, u, v, p
        
        elif self.eq == 'rans':
            raw_mut = out[:,4:5]
            # Enforce positivity of muthat
            muthat = torch.nn.functional.softplus(raw_mut) + 1e-8
            return rho, u, v, p, muthat


    def net_fields(self, x=None, y=None, use_dropout=False, role=None):
        """Predict nondimensional flow fields for the requested graph role.

        Parameters
        ----------
        x, y : torch.Tensor or None, optional
            Coordinates for the MLP and the GNN residual and query roles.
            The other GNN roles use stored coordinates.
        use_dropout : bool, optional
            Whether dropout is enabled.
        role : {"all_training_nodes", "data", "residual", "validation", "query"} or None
            GNN evaluation role. ``all_training_nodes`` returns fields in
            ``X_graph_train`` row order for both forward and inverse problems.
            The MLP ignores the role.

        Returns
        -------
        tuple of torch.Tensor
            Predicted fields for the configured equation.
        """
        
        if self.net_arch == "mlp" or role in ("residual", "query"):
            if x is None or y is None:
                raise ValueError("Coordinate-based field evaluation requires both x and y.")
            X = torch.cat([x, y], dim=1)

        # MLP
        if self.net_arch == "mlp":
            out = self.forward(X, use_dropout)
            return self.output_to_fields(out)

        # GNN
        elif self.net_arch == "gnn":
            if self.problem == "inverse" and role != "all_training_nodes":
                raise NotImplementedError(
                    f"Inverse GNN field evaluation for role={role!r} is not implemented. "
                    "Direct training measurements use role='all_training_nodes'."
                )

            if role in ("all_training_nodes", "data"):
                out_graph = self.forward(
                    self.X_graph_train,
                    edge_index=self.edge_index_train,
                    edge_attr=self.edge_attr_train,
                )
                if role == "data":
                    out_graph = out_graph[self.data_slice]
                return self.output_to_fields(out_graph)

            # GNN PDE residual evaluation
            if role == "residual":
                if self.X_res is None:
                    raise ValueError("GNN residual evaluation requires " \
                                     "collocation points.")
                
                if X.shape[0] != self.n_res:
                    raise ValueError("The number of residual coordinates passed " \
                                     "to net_fields does not match the number of " \
                                     "collocation nodes. " \
                                    f"Expected {self.n_res}, received {X.shape[0]}.")

                # X contains the collocation coordinates with
                # requires_grad=True.
                #
                # The supervised-data coordinates remain fixed, but they are
                # included in the GNN forward pass so the complete training
                # graph is used for message passing.                
                X_graph = torch.cat([self.X_data.detach(), X], dim=0)

                # Normalize without detach so the dependence on the residual
                # coordinates is preserved. Note that, this normalisation is
                # because I will generate a new edge_attr_res, which is
                # differentiable.
                X_graph_norm = self.normalize_input(X_graph)

                # Keep the same fixed graph connectivity, but reconstruct the
                # geometric edge attributes from the differentiable coordinates.
                edge_attr_res = self.network.build_edge_attr(
                    X_graph_norm,
                    self.edge_index_train,
                )

                # Note that the graph was already created with a normalised data,
                # although X_graph is going to be normalised in forward.
                out_graph = self.forward(X_graph, use_dropout=False, 
                                        edge_index=self.edge_index_train, 
                                        edge_attr=edge_attr_res)
                
                # Only collocation node predictions are used by the PDE loss.
                out = out_graph[self.res_slice]
                return self.output_to_fields(out)
        
            if role == "validation":        
                if self.X_graph_val is None:
                    raise ValueError("Validation graph has not been initialized.")
                
                out_graph = self.forward(self.X_graph_val, use_dropout=False, 
                                         edge_index=self.edge_index_val,
                                         edge_attr=self.edge_attr_val)
                
                return self.output_to_fields(out_graph)


            # GNN arbitrary query or prediction
            if role == "query":
                X_query_norm = self.normalize_input(X.detach())

                # Create a graph for prediction
                edge_index_query, edge_attr_query = \
                    self.network.build_graph(X_query_norm)

                out_graph = self.forward(X, use_dropout=False,
                                         edge_index=edge_index_query,
                                         edge_attr=edge_attr_query)

                return self.output_to_fields(out_graph)
     
            raise ValueError(
                "GNN net_fields requires role='all_training_nodes', 'data', "
                "'residual', 'validation', or 'query'."
            )

        else:  
            raise ValueError(f"Unknown network architecture: {self.net_arch}")
        
    def fit(self):
        """Train with Adam followed by optional L-BFGS refinement.

        Returns
        -------
        None
            Model parameters and loss histories are updated in place.
        """

        # Training=True
        self.train()

        if self.use_adam:
            # Adam loop
            if self.verbose:
                print("---------------------------------------")
                print("Adam optimization")

            # Use dropout for Adam optimisation
            self.enable_data_dropout = True

            for it in range(1, self.n_adam_iter + 1):
                self.optimizer_adam.zero_grad()
                
                # Loss function
                loss, data_loss, res_loss, terms = loss_fn(
                    self, 
                    return_terms=True
                )                
                
                # Backward propagation
                loss.backward()
                # Adam step
                self.optimizer_adam.step()
                # Scheduler
                self.scheduler.step()
                
                #Store losses
                self.ldata.append(data_loss.item())
                self.lres.append(res_loss.item())
                self.loss.append(loss.item())
                self.n_epoch += 1

                # validation data loss function
                if self.has_validation:
                    self.lval.append(validation_loss_fn(self).item())

                # Print
                if it % self.io_loss == 0:
                    print_loss(self, it, loss.detach(), terms)

        if self.use_lbfgs:
            # L-BFGS loop
            if self.verbose:
                print("---------------------------------------")
                print("L-BFGS optimization")

            # Do not use dropout for L-FBGS optimisation
            self.enable_data_dropout = False

            for it in range(1, self.n_lbfgs_iter + 1):
                def closure():
                    """Recompute the differentiable loss for one L-BFGS step.

                    Returns
                    -------
                    torch.Tensor
                        Total training loss with gradients computed.
                    """
                    self.optimizer_lbfgs.zero_grad()
                    loss, _, _ = loss_fn(self)
                    loss.backward()
                    return loss

                self.optimizer_lbfgs.step(closure)

                # Recompute once for logging
                loss, data_loss, res_loss, terms = loss_fn(
                    self,
                    return_terms=True)
                            
                self.ldata.append(data_loss.item())
                self.lres.append(res_loss.item())
                self.loss.append(loss.item())
                self.n_epoch += 1   # increment once per LBFGS outer step

                # validation data loss function
                if self.has_validation:
                    self.lval.append(validation_loss_fn(self).item())

                # Print
                if it % self.io_loss == 0:
                    print_loss(self, it, loss.detach(), terms)

        # After training, disable dropout by default
        self.enable_data_dropout = False
        self.eval()
    
    @torch.no_grad()
    def predict(self, x, y):
        """Predict dimensional flow variables at physical coordinates.

        Parameters
        ----------
        x, y : array_like
            Query coordinates with shape ``(N,)`` or ``(N, 1)``.

        Returns
        -------
        tuple of numpy.ndarray
            Dimensional Euler fields ``(rho, u, v, p)`` or RANS fields with
            turbulent viscosity appended.
        """

        # Training=False
        self.eval()

        x = np.asarray(x) / self.Lref
        y = np.asarray(y) / self.Lref
        if x.ndim == 1: x = x[:, None]
        if y.ndim == 1: y = y[:, None]

        x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device)

        if self.eq == 'euler':
            rho, u, v, p = self.net_fields(x_t, y_t, role="query")

            rhod, ud, vd, pd = self.get_dimensional_data(rho, u, v, p)
            return (
                rhod.cpu().numpy(), 
                ud.cpu().numpy(), 
                vd.cpu().numpy(), 
                pd.cpu().numpy()
            )

        elif self.eq == 'rans':
            rho, u, v, p, muthat = self.net_fields(x_t, y_t, role="query")
            
            # Rescaling back to mutstar
            mutstar = self.mut_scale * muthat

            rhod, ud, vd, pd, mutd = self.get_dimensional_data(rho, u, v, p, mutstar)
            
            return (
                rhod.cpu().numpy(),
                ud.cpu().numpy(),
                vd.cpu().numpy(),
                pd.cpu().numpy(),
                mutd.cpu().numpy()
            )

    def _prepare_cfd_observed(self, cfd_dataset):
        """Convert field observation masks to tensors on the model's device.

        Parameters
        ----------
        cfd_dataset : dict or None
            CFD dataset with optional field masks under ``"observed"``.

        Returns
        -------
        dict or None
            Boolean tensors grouped by field, or None if no masks exist.
        """

        if cfd_dataset is None or "observed" not in cfd_dataset:
            return None

        return {
            field: torch.tensor(
                observed, dtype=torch.bool, device=self.device
            ).reshape(-1, 1)
            for field, observed in cfd_dataset["observed"].items()
        }

    def _prepare_cfd_split(self, cfd_datasets, suffix, fit_scale=False):
        """Convert one prepared CFD split into nondimensional model tensors.

        Parameters
        ----------
        split : dict or None
            Physical coordinate and flow-field arrays with shape ``(N, 1)``.
            Required keys are ``x``, ``y``, ``rho``, ``u``, ``v``, and ``p``,
            each followed by ``suffix``. The corresponding ``mut`` key is
            required for RANS. If ``None``, no tensors are prepared.
            Optional ``observed`` masks select measured entries per field.
        suffix : str
            Dataset suffix, such as ``"train"``, ``"val"``, or ``"test"``.
        fit_scale : bool, optional
            Whether to fit the RANS viscosity scale from this split.
            Otherwise, reuse the scale fitted from the training data.

        Returns
        -------
        tuple or None
            ``(X, x, y, rho, u, v, p, mut)`` on the model device, where
            ``X`` has shape ``(N, 2)`` and the remaining tensors have shape
            ``(N, 1)``. Coordinates and flow fields are nondimensional;
            RANS viscosity is additionally divided by ``mut_scale``.
            The ``mut`` entry is ``None`` for Euler, and the entire return
            value is ``None`` when ``split`` is ``None``.
        """

        if cfd_datasets is None and self.problem == "inverse":
                return (None,) * 8 

        return self._prepare_torch_cfd_data(
            xdata=cfd_datasets[f"x{suffix}"],
            ydata=cfd_datasets[f"y{suffix}"],
            rhodata=cfd_datasets[f"rho{suffix}"],
            udata=cfd_datasets[f"u{suffix}"],
            vdata=cfd_datasets[f"v{suffix}"],
            pdata=cfd_datasets[f"p{suffix}"],
            mutdata=cfd_datasets.get(f"mut{suffix}"),
            fit_scale=fit_scale,
            observed=cfd_datasets.get("observed"),
        )

    def _prepare_torch_cfd_data(self, xdata, ydata, rhodata, udata,
                                      vdata, pdata, mutdata=None, 
                                      fit_scale=False, observed=None):
        """Nondimensionalize supervised arrays and convert them to tensors.

        Parameters
        ----------
        xdata, ydata : numpy.ndarray
            Physical coordinate columns with shape ``(N, 1)``.
        rhodata, udata, vdata, pdata : numpy.ndarray
            Physical density, velocity components, and pressure, each with
            shape ``(N, 1)``.
        mutdata : numpy.ndarray or None, optional
            Physical turbulent viscosity with shape ``(N, 1)``. Required
            for RANS and ignored for Euler. Entries with a false observation
            mask may be NaN, including the entire array.
        fit_scale : bool, optional
            Whether to fit ``mut_scale`` from the 95th percentile of the
            nondimensional RANS viscosity, falling back to 1.0 if it is
            nonpositive or unobserved. Otherwise, reuse the fitted scale.
        observed : dict or None, optional
            Boolean arrays with shape ``(N, 1)`` for each observed field.
            Unobserved entries may be NaN and are excluded from scaling.

        Returns
        -------
        tuple
            ``(Xdata, x, y, rho, u, v, p, mut)`` as float32 tensors on the
            model device. ``Xdata`` has shape ``(N, 2)`` and the remaining
            tensors have shape ``(N, 1)``. Coordinates and flow fields are
            nondimensional; RANS viscosity is additionally divided by
            ``mut_scale``. The ``mut`` entry is ``None`` for Euler.

        Raises
        ------
        ValueError
            If RANS viscosity is missing, or if ``fit_scale`` is false and
            no viscosity scale has been fitted.
        """

        # Non-dimensional data
        xstar, ystar, rhostar, ustar, vstar, pstar, mutstar = \
            self.get_nondimensional_data(xdata, ydata, rhodata, udata, vdata, 
                                         pdata, mutdata)
        
        # Turbulent viscosity scaling
        if self.eq == "rans":
            if mutstar is None:
                raise ValueError("For run.equation=rans, mu_t must be provided.")

            if fit_scale:
                mut_observed = mutstar
                if observed is not None:
                    mut_observed = mutstar[observed["mut"]]

                if mut_observed.size:
                    self.mut_scale = float(
                        np.percentile(mut_observed, 95.0)
                    )
                else:
                    self.mut_scale = 1.0

                if (
                    not np.isfinite(self.mut_scale)
                    or self.mut_scale <= 0.0
                ):
                    self.mut_scale = 1.0

            elif not hasattr(self, "mut_scale"):
                raise ValueError(
                    "mut_scale has not been defined. " \
                    "Call this method first with fit_scale=True using the training" \
                    " data."
                )
            muthat = mutstar / self.mut_scale
        else:
            muthat = None

        # Coordinates
        Xdata = np.concatenate([xstar, ystar], axis=1)
        Xdata = torch.tensor(Xdata, dtype=torch.float32, device=self.device)
        x = Xdata[:, 0:1]
        y = Xdata[:, 1:2]
        # Physical variables
        rho = torch.tensor(rhostar, dtype=torch.float32, device=self.device)
        u = torch.tensor(ustar, dtype=torch.float32, device=self.device)
        v = torch.tensor(vstar, dtype=torch.float32, device=self.device)
        p = torch.tensor(pstar, dtype=torch.float32, device=self.device)
        if self.eq == "rans":
            mut = torch.tensor(muthat, dtype=torch.float32, device=self.device)
        else:
            mut = None

        return Xdata, x, y, rho, u, v, p, mut

    def _prepare_torch_collocation_data(self, collocation_dataset):
        """Convert collocation coordinates to nondimensional tensors.

        Parameters
        ----------
        collocation_dataset : dict
            Physical coordinates under ``"xf"`` and ``"yf"``.

        Returns
        -------
        tuple
            Tensors ``(Xf, xf, yf)`` on the model's device, or three None
            values for supervised models.
        """

        if collocation_dataset is None or self.model == "pinn":
            xf = collocation_dataset["xf"]
            yf = collocation_dataset["yf"]

            # Non-dimensional coordiantes (collocation points for PINNs)
            xfstar, yfstar = self.get_nondimensional_coord(xf, yf)
            # Data coordiantes
            Xf = np.column_stack([xfstar, yfstar])
            # Spatial coordinates
            Xf = torch.tensor(Xf, dtype=torch.float32, device=self.device)
            xf = Xf[:,0:1]
            yf = Xf[:,1:2]
        else:
            Xf = None
            xf = None
            yf = None

        return Xf, xf, yf

    def _prepare_observation_split(
        self, 
        observation_datasets,
        subset,
    ):
        """Prepare one observation split as a mapping of modality tensors.

        Parameters
        ----------
        observation_datasets : dict or None
            Output of prepare_observation_datasets(). 
            Schlieren, velocity profiles and pressure taps
        subset : {"training", "validation", "test"}
            Dataset split to prepare.

        Returns
        -------
        dict
            Available nonempty modalities, each containing "X" and "value".
        """

        if subset not in ("training", "validation", "test"):
            raise ValueError(f"Unknown observation subset: {subset}")

        if observation_datasets is None:
            return {}

        velocity_profiles = observation_datasets.get("velocity_profiles") or {}
        modalities = {
            "velocity_u": velocity_profiles.get("u"),
            "velocity_v": velocity_profiles.get("v"),
            "pressure_taps": observation_datasets.get("pressure_taps"),
            "schlieren": observation_datasets.get("schlieren"),
        }

        obs_split = {
            name: dataset.get(subset) if dataset is not None else None
            for name, dataset in modalities.items()
        }

        # Reference scales for the measured values.
        value_scales = {
            "velocity_u": self.Uref,
            "velocity_v": self.Uref,
            "pressure_taps": self.pref,
            "schlieren": self.rhoref / self.Lref,
        }

        # Convert each available modality into tensors.
        prepared = {}

        for name, split in obs_split.items():
            if split is None:
                continue

            tensors = self._prepare_torch_observation_data(
                split,
                value_scale=value_scales[name],
                name=f"{name}/{subset}",
            )

            if tensors is not None:
                prepared[name] = tensors

        return prepared

    def _prepare_torch_observation_data(
        self, 
        split,  
        value_scale,
        name,
    ):
        """Convert one observation split to nondimensional tensors.

        Parameters
        ----------
        split : dict
            Physical coordinates ``"X"`` and observed values ``"value"``.
        value_scale : float
            Positive reference scale for the observed values.
        name : str
            Dataset label used in error messages.

        Returns
        -------
        dict or None
            Tensors under ``"X"`` and ``"value"`` on the model's device,
            or None if the split is empty.
        """

        for scale in (self.Lref, value_scale):
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(
                    f"{name}: reference scales must be finite and positive"
                )

        # Get non-dimensional data
        X = split["X"] / self.Lref
        value = split["value"] / value_scale

        # Torch tensor
        X = torch.tensor(
            X,
            dtype=torch.float32,
            device=self.device,
        )

        # Torch tensor
        value = torch.tensor(
            value,
            dtype=torch.float32,
            device=self.device,
        )

        if value.shape != (X.shape[0], 1):
            raise ValueError(
                f"{name}: expected values with shape ({X.shape[0]}, 1), "
                f"received {tuple(value.shape)}"
            )

        if X.shape[0] == 0:
            return None

        return {
            "X": X,
            "value": value
        }
        
    def get_dimensional_data(self, rho, u, v, p, mut=None):
        """Restore dimensional units to nondimensional flow fields.

        Parameters
        ----------
        rho, u, v, p : torch.Tensor
            Nondimensional density, velocity, and pressure.
        mut : torch.Tensor or None, optional
            Nondimensional turbulent viscosity.

        Returns
        -------
        tuple of torch.Tensor
            Dimensional fields for the configured equation.
        """
        
        rhod = rho * self.rhoref
        ud = u * self.Uref
        vd = v * self.Uref
        pd = p * (self.rhoref * self.Uref * self.Uref)

        if self.eq == 'euler':
            return rhod, ud, vd, pd
        elif self.eq == 'rans':
            mutd = mut * self.muref
            return rhod, ud, vd, pd, mutd 

    def get_nondimensional_data(self, x, y, rho, u, v, p, mut=None):
        """Nondimensionalize coordinates and physical flow fields.

        Parameters
        ----------
        x, y : numpy.ndarray
            Physical coordinates.
        rho, u, v, p : numpy.ndarray
            Physical density, velocity, and pressure.
        mut : numpy.ndarray or None, optional
            Physical turbulent viscosity.

        Returns
        -------
        tuple of numpy.ndarray
            Nondimensional coordinates and fields; viscosity is ``None`` for
            Euler.
        """

        xstar = x / self.Lref
        ystar = y / self.Lref
        rhostar = rho / self.rhoref
        ustar = u / self.Uref
        vstar = v / self.Uref
        pstar = p / (self.rhoref * self.Uref * self.Uref)
        # Turbulent dynamic viscosity (this quatity came form CFD RANS)
        if self.eq == 'rans':
            if mut is None:
                raise ValueError("For equation='rans', mut must be provided.")
            mutstar = mut / self.muref
        elif self.eq == 'euler':
            mutstar = None
 
        return xstar, ystar, rhostar, ustar, vstar, pstar, mutstar

    def get_nondimensional_coord(self, x, y):
        """Nondimensionalize physical coordinates.

        Parameters
        ----------
        x, y : numpy.ndarray
            Physical coordinates.

        Returns
        -------
        tuple of numpy.ndarray
            Nondimensional x and y coordinates.
        """

        xstar = x / self.Lref
        ystar = y / self.Lref
 
        return xstar, ystar

    def evaluate_forward(self, xdata, ydata, rhodata,
                     udata, vdata, pdata, mutdata=None, observed=None):
        """Compute error metrics on held-out forward (cfd) test data.
            
        Parameters
        ----------
        xdata, ydata : numpy.ndarray
            Test-point coordinates.
        rhodata, udata, vdata, pdata : numpy.ndarray
            Reference test values for density, velocity, and pressure.
        mutdata : numpy.ndarray or None, optional
            Reference eddy viscosity for RANS cases.
        observed : dict or None, optional
            Boolean arrays selecting the available targets for each field.

        Returns
        -------
        dict
            Error metrics for the test dataset.
        """

        self.eval()

        # Non-dimensionalize data using the same scaling as training
        xstar, ystar, rhostar, ustar, vstar, pstar, mutstar = \
            self.get_nondimensional_data(xdata, ydata, rhodata, udata,
                                         vdata, pdata, mutdata)

        # Coordinates
        X = np.column_stack((xstar, ystar))

        # Torch tensors
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        rho_true = torch.tensor(rhostar, dtype=torch.float32,
                                device=self.device).reshape(-1, 1)
        u_true = torch.tensor(ustar, dtype=torch.float32,
                              device=self.device,).reshape(-1, 1)
        v_true = torch.tensor(vstar, dtype=torch.float32,
                              device=self.device).reshape(-1, 1)
        p_true = torch.tensor(pstar, dtype=torch.float32,
                              device=self.device,).reshape(-1, 1)

        if self.eq == "rans":
            if mutstar is None:
                raise ValueError("For RANS evaluation, mutdata must be provided.")

            mut_true = torch.tensor(mutstar, dtype=torch.float32, 
                                    device=self.device).reshape(-1, 1)

        with torch.no_grad():
            x_t = X[:, 0:1]
            y_t = X[:, 1:2]

            if self.eq == "euler":
                rho_pred, u_pred, v_pred, p_pred = \
                    self.net_fields(x_t, y_t, use_dropout=False, role="query")

            elif self.eq == "rans":
                rho_pred, u_pred, v_pred, p_pred, muthat_pred = \
                    self.net_fields(x_t, y_t, use_dropout=False, role="query")

                # Recover mutstar
                mut_pred = self.mut_scale * muthat_pred

        metrics = {}

        # Obtain prescribed fields if any
        fields = {
            "rho": (rho_pred, rho_true),
            "u": (u_pred, u_true),
            "v": (v_pred, v_true),
            "p": (p_pred, p_true),
        }
        if self.eq == "rans":
            fields["mut"] = (mut_pred, mut_true)

        masks = None
        if observed is not None:
            # Receives true or false if the point was prescribed ot not
            masks = self._prepare_cfd_observed({"observed": observed})

        for field, (pred, true) in fields.items():
            if masks is not None:
                selected = masks[field]

                if not torch.any(selected):
                    continue
                pred = pred[selected]
                true = true[selected]

            metrics[field] = compute_metrics(pred, true)

        return metrics

    def evaluate_inverse(self, test_observation):
        """Compute error metrics on held-out inverse test data.

        Parameters
        ----------
        test_observation : dict
            Nondimensional test observations grouped by modality, each
            containing coordinate tensors ``"X"`` and targets ``"value"``.

        Returns
        -------
        dict
            Metrics for available observations, or an empty dict if none exist.
        """

        # Switch to evaluation mode, affecting layers such as dropout 
        # and BatchNorm.    
        # Gradients remain available for computing Schlieren density 
        # derivatives.
        self.eval()

        metrics = {}

        if "schlieren" in test_observation:
            schlieren = test_observation["schlieren"]
            x_obs_sch = schlieren["X"][:,0:1].detach().requires_grad_(True)
            y_obs_sch = schlieren["X"][:,1:2].detach().requires_grad_(True)
            sch_obs_true = schlieren["value"].reshape(-1,1)
            # Prediction: Note that it predicts density (rho)
            rho_obs_pred = self.net_fields(
                x_obs_sch, y_obs_sch, use_dropout=False, role="query"
            )[0]

            # Calculate density gradient - schlieren
            if self.schlieren_grad_type == "grad_x":
                sch_obs_pred = grad(rho_obs_pred, x_obs_sch)
    
            elif self.schlieren_grad_type == "grad_y":
                sch_obs_pred = grad(rho_obs_pred, y_obs_sch)

            elif self.schlieren_grad_type == "magnitude":
                drho_dx = grad(rho_obs_pred, x_obs_sch)
                drho_dy = grad(rho_obs_pred, y_obs_sch)

                eps = 1e-8 
                sch_obs_pred = torch.sqrt(
                    drho_dx.square() + drho_dy.square() + eps**2
                )

            else:
                raise ValueError(
                    "Unsupported schlieren_grad_type: "
                    f"{self.schlieren_grad_type!r}. "
                    "Expected 'grad_x', 'grad_y', or 'magnitude'."
                )

            # Schlieren metric
            metrics["sch_obs"] = compute_metrics(sch_obs_pred, sch_obs_true)

        if "velocity_u" in test_observation:
            velocity_u = test_observation["velocity_u"]
            x_obs_u = velocity_u["X"][:,0:1]
            y_obs_u = velocity_u["X"][:,1:2]
            u_obs_true = velocity_u["value"].reshape(-1,1)
            # Prediction
            u_obs_pred = self.net_fields(x_obs_u, y_obs_u, use_dropout=False, 
                                         role="query")[1]        
            # u-velocity metric
            metrics["u_obs"] = compute_metrics(u_obs_pred, u_obs_true)

        if "velocity_v" in test_observation:
            velocity_v = test_observation["velocity_v"]
            x_obs_v = velocity_v["X"][:,0:1]
            y_obs_v = velocity_v["X"][:,1:2]
            v_obs_true = velocity_v["value"].reshape(-1,1)
            # Predition
            v_obs_pred = self.net_fields(x_obs_v, y_obs_v, use_dropout=False, 
                                         role="query")[2]    
            # v-velocity metric
            metrics["v_obs"] = compute_metrics(v_obs_pred, v_obs_true)

        if "pressure_taps" in test_observation:
            pressure_taps = test_observation["pressure_taps"]
            x_obs_p = pressure_taps["X"][:,0:1]
            y_obs_p = pressure_taps["X"][:,1:2]
            p_obs_true = pressure_taps["value"].reshape(-1,1)
            # Prediction
            p_obs_pred = self.net_fields(x_obs_p, y_obs_p, use_dropout=False, 
                                        role="query")[3]        
            # pressure metric
            metrics["p_obs"] = compute_metrics(p_obs_pred, p_obs_true)

        return metrics

    def save_model(self, filepath, filename):
        """Save model and training state to a checkpoint.

        Parameters
        ----------
        filepath : str or path-like
            Checkpoint directory.
        filename : str
            Checkpoint name without the ``.pth`` extension.

        Returns
        -------
        None
            State is written to disk.
        """

        # Save adam optimzer
        optimizer_adam_state = (
            self.optimizer_adam.state_dict()
            if hasattr(self, "optimizer_adam")
            else None
        )

        # Save lbfgs optimizer
        optimizer_lbfgs_state = (
            self.optimizer_lbfgs.state_dict()
            if hasattr(self, "optimizer_lbfgs") and self.optimizer_lbfgs is not None
            else None
        )

        # Save scheduler for adam optimizer
        scheduler_state = (
            self.scheduler.state_dict()
            if hasattr(self, "scheduler") and self.scheduler is not None
            else None
        )

        # Create checkpoint
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "optimizer_adam_state_dict": optimizer_adam_state,
            "optimizer_lbfgs_state_dict": optimizer_lbfgs_state,
            "scheduler_state_dict": scheduler_state,
            "n_epoch": getattr(self, "n_epoch", 0),
            "loss": getattr(self, "loss", []),
            "ldata": getattr(self, "ldata", []),
            "lres": getattr(self, "lres", []),
            "params": self.params if hasattr(self, "params") else None,
            "lb": self.lb.detach().cpu() if torch.is_tensor(self.lb) else self.lb,
            "ub": self.ub.detach().cpu() if torch.is_tensor(self.ub) else self.ub,
        }

        # Path
        fullpath = os.path.join(filepath, filename)
        # Save model
        torch.save(checkpoint, fullpath + ".pth")
        print("---------------------------------------")                
        print(f"Model saved to: {fullpath}")

    def load_model(self, filepath, filename):
        """Restore model and available training state from a checkpoint.

        Parameters
        ----------
        filepath : str or path-like
            Checkpoint directory.
        filename : str
            Checkpoint name without the ``.pth`` extension.

        Returns
        -------
        None
            State is restored in place.
        """
        
        # Path
        fullpath = os.path.join(filepath, filename)
        # Load checkpoint
        checkpoint = torch.load(fullpath + '.pth',
                                map_location=self.device)

        self.load_state_dict(checkpoint["model_state_dict"])

        if checkpoint.get("optimizer_adam_state_dict") is not None \
            and hasattr(self, "optimizer_adam"):
            self.optimizer_adam.load_state_dict(checkpoint["optimizer_adam_state_dict"])

        if (checkpoint.get("optimizer_lbfgs_state_dict") is not None 
            and hasattr(self, "optimizer_lbfgs") and self.optimizer_lbfgs is not None):
            self.optimizer_lbfgs.load_state_dict(checkpoint["optimizer_lbfgs_state_dict"])

        if (checkpoint.get("scheduler_state_dict") is not None 
            and hasattr(self, "scheduler") and self.scheduler is not None):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.n_epoch = checkpoint.get("n_epoch", 0)
        self.loss = checkpoint.get("loss", [])
        self.ldata = checkpoint.get("ldata", [])
        self.lres = checkpoint.get("lres", [])

        if "lb" in checkpoint:
            self.lb = checkpoint["lb"].to(self.device) \
                if torch.is_tensor(checkpoint["lb"]) else checkpoint["lb"]
        if "ub" in checkpoint:
            self.ub = checkpoint["ub"].to(self.device) \
                if torch.is_tensor(checkpoint["ub"]) else checkpoint["ub"]

        print("---------------------------------------")
        print(f"Model loaded from: {filepath}")

    def get_data_loss(self):
        """Return the supervised data-loss history.

        Returns
        -------
        list of float
            Data loss recorded after each optimizer step.
        """
        return self.ldata

    def get_residual_loss(self):
        """Return the physical-residual loss history.

        Returns
        -------
        list of float
            Residual loss recorded after each optimizer step.
        """
        return self.lres

    def get_total_loss(self):
        """Return the total-loss history.

        Returns
        -------
        list of float
            Total loss recorded after each optimizer step.
        """
        return self.loss
    
    def get_validation_data_loss(self):
        """Return the validation-loss history.

        Returns
        -------
        list of float
            Validation loss recorded after each optimizer step.
        """
        return self.lval
    
    def get_n_epoch(self):
        """Return the number of completed optimizer iterations.

        Returns
        -------
        int
            Number of recorded training steps.
        """
        return self.n_epoch
    
    def callback(self, it, loss_value):
        """Print a compact iteration and loss update.

        Parameters
        ----------
        it : int
            Iteration number.
        loss_value : float
            Current loss value.

        Returns
        -------
        None
            The update is written to standard output.
        """
        print(f"It: {it}, Loss: {loss_value:.3e}")
