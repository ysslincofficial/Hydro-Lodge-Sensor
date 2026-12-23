# Hydro Lodge Sensor Research

Part of the [Hydro Lodge project](https://github.com/ysslincofficial/Hydro-Lodge-App), which brings together indoor-growing resources, a companion app, community learning, and experimental sensing.

This repository investigates Electrical Impedance Tomography (EIT) as a way to study conductivity changes beneath the soil surface, with a particular interest in plant-root development. It contains measurement-acquisition code, experimental scan data, and reconstruction outputs. These conductivity reconstructions are not confirmed images of individually resolved roots; establishing what can be reliably inferred remains part of the research and validation work.

## What the repository contains

- Measurement and scan-management scripts for the Analog Devices CN0565 EIT platform and associated hardware.
- Experimental measurements from dry- and wet-soil tests.
- Three-dimensional finite-element reconstruction workflows and VTK outputs for visualization.
- Comparisons using different frequencies and regularization approaches, including Tikhonov, Kotre, and Gaussian methods.

The hardware and software are experimental. Results depend on the setup, soil conditions, electrode configuration, and reconstruction assumptions; they should not be treated as validated root imaging.

## Project context and related repositories

See the [Hydro Lodge project gateway](https://github.com/ysslincofficial/Hydro-Lodge-App) for the overall mission, current status, app preview, related repositories, and support priorities. Sensor and companion-app integration is in development; this repository is a separate research component.

## License

Original Hydro Lodge project materials in this repository are governed by the single [Hydro Lodge project MIT License](https://github.com/ysslincofficial/Hydro-Lodge-App/blob/main/LICENSE). Third-party software, data, and materials remain subject to their own terms.
