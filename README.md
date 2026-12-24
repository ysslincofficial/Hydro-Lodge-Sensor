# Overview
Hydro Lodge Sensor is an experimental Electrical Impedance Tomography (EIT) research project investigating whether electrical measurements can reveal plant-root growth beneath soil. Using 24 electrodes arranged in three rings, the system collects 504 measurements per scan and reconstructs estimated three-dimensional conductivity changes.

## Purpose
The project explores the possibilities and limitations of technology in agriculture, including observing underground plant growth without disturbing the soil. Its research has educational value and contributes to a broader knowledge base about plant development, growing conditions and regional agricultural resources.

## Relationship to Other Projects
Hydro Lodge Sensor is a research component of Hydro Lodge, part of the Physical pillar of [YSSL Inc.](https://github.com/ysslincofficial/YSSL-Inc-Official). It provides experimental measurement and reconstruction research alongside the physical growing system and its supporting digital components.

## Repository Contents
Supporting development is organized across:
- [Hydro Lodge](https://github.com/ysslincofficial/Hydro-Lodge): Central project overview and growing-system development.
- [Hydro Lodge App](https://github.com/ysslincofficial/Hydro-Lodge-App): Companion application.
- [Hydro Lodge Server](https://github.com/ysslincofficial/Hydrolodge-Server): Backend services and data management.
- [Hydro Lodge General](https://github.com/ysslincofficial/Hydrolodge-General-Repo): Technical references and draft API schema.
- [Hydro Lodge WordPress](https://github.com/ysslincofficial/HydroLodge-WordPress): Website development materials.
- [Hydro Lodge WordPress Database](https://github.com/ysslincofficial/Hydrolodge-WordPress-Database): Database-related files.

## Setup and Running
Instructions extracted from the repository code using ChatGPT; these are not deployment instructions written or approved by the original development team. Install Python dependencies with `python -m pip install numpy scipy matplotlib pyadi-iio`. Run the simulation with `python cn0565_eit_runexample.py demo3d`. For hardware acquisition, connect the CN0565 and ADICUP3029, then run `python cn0565_measure.py --freq 10000 --label baseline` and repeat with `--label sample` after changing the pot state. The default 168-reading chunks require manual board resets when prompted. Reconstruct the scans with `python cn0565_recon_vtk.py path/to/baseline.npy path/to/sample.npy`. Open the generated VTK files in ParaView. Hardware acquisition may require setting the correct device URI with `--uri`.

## Development Status
The Northeastern University team demonstrated that EIT measurements can produce partial three-dimensional representations of root-related structures beneath soil, including measurable boundaries. Testing included soil-only baselines, ginger roots and green onions in dry and wet soil. The reconstructions are experimental conductivity estimates, not continuous or detailed images of individual roots; further validation and resolution improvements remain necessary.

## Development Direction
Development will expand the research into plant-growth measurement, visualization and educational applications. The longer-term direction is to build knowledge about plant development and regional growing conditions, informing resource planning and future industrial-scale aquaculture research within Hydro Lodge.

## Licensing
Original Hydro Lodge materials owned by or authorized for licensing by YSSL Inc. are governed by the [Hydro Lodge MIT License](https://github.com/ysslincofficial/Hydro-Lodge-App/blob/main/LICENSE). Third-party materials remain subject to their respective terms.

## Support
Support helps advance EIT experimentation, research and future development of Hydro Lodge.

[Support YSSL Inc. on GitHub Sponsors](https://github.com/sponsors/ysslincofficial) or contact [hi@yoursweetspot.life](mailto:hi@yoursweetspot.life).
