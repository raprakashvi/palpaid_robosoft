# PalpAid: Multimodal Pneumatic Tactile Sensor for Tissue Palpation
Devi Yuliarti, Ravi Prakash, Hiu Ching Cheung, Amy Strong, Patrick J. Codd, and Shan Lin

*Duke University* | *Arizona State University* 

<a href="https://raprakashvi.github.io/palpaid/#" target="_blank">[Project Website]</a> | <a href="https://www.youtube.com/watch?v=_mmzDbw0OuI" target="_blank">[Video]</a> | <a href="https://arxiv.org/abs/2512.19010" target="_blank">[arXiv]</a>

<p align="center">
<img width="900" alt="System Overview" src="https://github.com/user-attachments/assets/6b46bdfd-e381-4de3-adf3-c34e034cc771" />
</p>

## Overview
Robot-assisted surgery often reduces touch to vision alone. PalpAid fills this sensory desert with a simple, low-profile, low-cost pneumatic tactile sensor that leverages contact dynamics: contact force induces an internal pressure change (pressure = event detection) and a distinctive acoustic signature (microphone) to support tissue delineation. Demonstrations include robustness to inflation–deflation, robotic integration, and classification on 3D-printed infill objects and ex vivo tissue.

The PalpAid system consists of the following
- EcoFlex flexible palpator tip
- ABS resin-printed enclosure
- MEMS microphone (ICS43434) inside the enclosure
- BMP280 pressure sensor
- 5V DC Pump and a solenoid valve (pneumatics)
- ESP32 microcontroller
- UR3e Manipulator and FT-300 Robotiq Force-Torque Sensor at end effector

## Sensor Fabrication
<p align="center">
<img width="720" height="432" alt="Mold" src="https://github.com/user-attachments/assets/e7c15c03-e417-4fc5-99ce-d20b268ee868" />
</p>

- A two-part (piston-cavity) 3D-printed mold is used to cast the Ecoflex palpator tip
- The enclosure is 3D-printed using an SLA printer for better surface finish
- Wire all electronics components based on the system architecture diagram
- All CAD files are included in the CAD folder

## How to Use
1. Assemble the sensor and attach it to a robotic manipulator (the authors used UR3e).
2. Using the provided pneumatics Arduino code in the pneumatics_code folder, conduct dimensional characterization by gradually changing the time interval for opening the solenoid valve (line 68) and measuring the height of the Ecoflex palpator tip.
3. Choose an appropriate time interval value to use for every palpation experiment to standardize initial tip dimensions, then close the program.
4. Switch the Arduino cable to the ESP32 USB-C cable on your laptop.
5. Through the esp32_mic_code folder, run the esp32_serial_mic.ino to record time-synchronized audio and pressure data, and listener_audio_pressure.py to save the data into your computer.
6. The analysis_plot folder contains Python plotter files to visualize different aspects of the data.
7. The machine_learning folder contains files to run SVM classification on the data.

## Citation
    ```bibtex
    @inproceedings{yuliarti2026palpaid,
      title={PalpAid: Multimodal Pneumatic Tactile Sensor for Tissue Palpation},
      author={Yuliarti, Devi and Prakash, Ravi and Cheung, Hiu Ching and Strong, Amy and Codd, Patrick J. and Lin, Shan},
      note = {Yuliarti, Devi and Prakash, Ravi contributed equally},
      booktitle={2026 IEEE International Conference on Soft Robotics (Robosoft)},
      year={2026},
      organization={IEEE}
    }
    ```

