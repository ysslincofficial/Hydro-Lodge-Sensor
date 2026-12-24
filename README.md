# Hydro Lodge Sensor Research

This repository contains experimental Electrical Impedance Tomography (EIT) measurement and reconstruction software for investigating conductivity changes beneath the soil surface. To see the project this is part of go to the [project overview](https://github.com/ysslincofficial/Hydro-Lodge) for mission and related repositories.

## Workflow

1. Configure the electrode arrangement around the soil container.
2. Use the acquisition scripts to collect measurements with the CN0565 EIT platform and associated hardware.
3. Save baseline and subsequent scans for comparison.
4. Run the finite-element reconstruction workflow to estimate conductivity distributions or changes.
5. Export reconstructions as VTK files for visualization and comparison.

The repository includes scripts for integrated EIT operation, measurement acquisition, scan management, reconstruction, and VTK export. The `results/` directory contains experimental dry- and wet-soil scans and reconstructions.

## Hardware and methods

The experimental setup uses the Analog Devices CN0565 EIT platform, an ADICUP3029 development board, and ADG2128 crosspoint switches, with configurable electrode arrangements supporting up to 24 channels. Reconstruction experiments include Tikhonov, Kotre, and Gaussian regularization approaches.

Hardware setup and Python dependencies must be configured for the local system before running acquisition or reconstruction scripts. The repository does not include a single packaged application or integrated app deployment.

## Interpretation

Reconstructions estimate conductivity distributions and changes. They are not confirmed images of individually resolved roots. Establishing whether and how reliably root structures can be distinguished remains part of the research and validation work.

## What support enables

Support helps us maintain the EIT acquisition and reconstruction workflow, run further soil experiments, and validate what conductivity measurements can and cannot show about changes beneath the soil. Root-level interpretations remain experimental, and we share methods and limitations alongside results.

We share what is working, what remains experimental, and what we are working toward.

**[Sponsor YSSL on GitHub Sponsors](https://github.com/sponsors/ysslincofficial)** to support our company-level work. For partnership inquiries or other support arrangements, contact [hi@yoursweetspot.life](mailto:hi@yoursweetspot.life).
## License

Original Hydro Lodge project materials are governed by the single [Hydro Lodge project MIT License](https://github.com/ysslincofficial/Hydro-Lodge-App/blob/main/LICENSE). The license applies to materials YSSL Inc. owns or is authorized to license; third-party software, data, and materials remain subject to their own terms.
