<!-- SPDX-License-Identifier: MIT -->

# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Added validation and test to the graph neural network model (#24)
- Added software development related files (#21)
- Added initial graph neural network (#20)
- Added selection of hidden layers to apply dropout (#17)
- Added exception for metrics (#27)
- Added postprocessing tool (#28)
- Added plots for traning, validation and test datasets (#31)
- Added docstrings and CONTRIBUTING.md (#40)
- Added observation data treatment for the inverse problem (#41)
- Added observation dataset preparation for inverse problem (#42)
- Added inverse problem for MLP architecture (#43)
- Added support for partial boundary condition information for inverse problems (#45)
- Added pip installation support for PIRFlow (#46)
- Added pirflow command-line entry point (#47)
- Added initial test suite and CI workflow (#48)
- Added GitHub Actions CI for automated tests (#51)
- Added initial documentation (#49)
- Added prescribed boundary conditions to the plots (#54)
- Added GradientAdaptiveWeights constructor and configuration (#56)
- Added training inverse graph (#57)
- Added pressure, velocity and boundary losses to graph prediction (#58)
- Added connection for pressure, velocity and boundary losses to inv GNN node prediction (#59)

### Changed
- Created a dedicated configuration directory (#19)
- Refactored the network classes using a common `BaseNetwork` (#18)
- Improved GNN architecture (#26)
- Refactored input and output handling in the main workflow (#29)
- Refactored network creation in the main workflow (#30)
- Refactored dataset splitting (#33)
- Refactored data sampling (#34)
- Refactored the main workflow (#35)
- Refactored the training pipeline (#36)
- Cleaned up the main workflow (#37)
- Enabled plotting for GPU runs (#50)
- Refactor CFD array reading (#53)

### Removed
- Removed collocation dataset definition (#32)

### Fixed
- Fixed plot scale for the scaled absolute error plot (#38)
- Fixed collocation points conditional for plotting (#39)
- Fixed configuration problem definition (#52)
