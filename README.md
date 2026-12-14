# Hydro Lodge | Electrical Impedance Tomography (EIT) Sensor
Exploring electrical imaging as a tool for investigating plant root development.

## About the Project
Hydro Lodge is an experimental sensor development project investigating Electrical Impedance Tomography (EIT) as a way to study structures and changes beneath the soil surface, with a particular interest in plant root development. The system uses electrical measurements collected through an array of electrodes to reconstruct spatial representations of conductivity within a soil-filled container. By comparing measurements over time, the project explores whether these changes can provide useful information about root development.

## The Technology
Electrical Impedance Tomography (EIT) is an imaging technique that uses electrical measurements to estimate the internal conductivity distribution of an object. In this project, electrical signals are applied through selected electrodes, while voltage measurements are collected across other electrode combinations. These measurements are processed to reconstruct changes in conductivity within the container. Because soil, water, and plant roots have different electrical properties, EIT may offer a way to investigate changes associated with root growth without relying on conventional visual imaging.

## How It Works
The current system follows a measurement and reconstruction process:
1. **Electrode configuration:** An array of electrodes is arranged around a cylindrical soil container.
2. **Electrical measurements:** The system applies electrical excitation and records impedance measurements across selected electrode combinations.
3. **Data acquisition:** Baseline and subsequent scans are collected and saved for analysis.
4. **Image reconstruction:** Measurements are processed using a three-dimensional finite-element model to estimate conductivity changes.
5. **Visualization:** Reconstruction results can be exported for three-dimensional visualization and comparison.

## Technical Implementation
**Hardware**
- Analog Devices CN0565 Electrical Impedance Tomography platform
- ADICUP3029 development board
- ADG2128 crosspoint switches for electrode selection
- Configurable electrode arrangements supporting up to 24 channels

**Software and processing**
The Python-based software supports measurement acquisition, scan management, metadata recording, baseline comparisons, and reconstruction.
The reconstruction pipeline uses a three-dimensional finite-element model and supports several regularization approaches, including Tikhonov, Kotre, and Gaussian methods. Results can be exported in VTK format for visualization.

## Repository Structure
| File | Purpose |
|---|---|
| `cn0565_eit.py` | Integrated measurement and reconstruction workflow |
| `cn0565_eit_runexample.py` | Three-dimensional EIT model and reconstruction example |
| `cn0565_measure.py` | Measurement acquisition and scan data recording |
| `cn0565_recon_vtk.py` | Reconstruction comparison and VTK export |
| `cn0565_scan504.py` | Electrode switching and measurement acquisition |
| `results/` | Directory for generated results |

## Research Focus
The project investigates whether changes in electrical conductivity can provide useful information about plant root development beneath the soil surface. The current software reconstructs conductivity distributions and changes from electrical measurements. These representations should not be interpreted as confirmed images of individually resolved roots. Establishing how reliably root structures can be distinguished remains part of the research and validation process.

## Collaboration and Development
Hydro Lodge is an ongoing research and development project, and we welcome interest from people who want to contribute to its development.
We are particularly interested in connecting with people working in or bringing expertise in areas such as:
- Electrical engineering and electronics
- Electrical Impedance Tomography and imaging research
- Python development and scientific computing
- Finite-element modelling and image reconstruction
- Plant science, soil science, and root research
- Data analysis and three-dimensional visualization

Contributions could include technical feedback, research perspectives, software improvements, experimental testing, data analysis, and new approaches to sensor development. Whether you are an experienced researcher, developer, engineer, or someone with a relevant interdisciplinary perspective, we invite you to explore the repository and get in touch through the project's GitHub discussions and issues. Contributions and collaborative development are welcome.

**To get involved email Marguerite Apotre at hi@yoursweetspot.life**
