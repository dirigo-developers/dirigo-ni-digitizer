# dirigo-ni-digitizer

[![PyPI version](https://img.shields.io/pypi/v/dirigo-ni-digitizer)](https://pypi.org/project/dirigo-ni-digitizer/)

Hardware plugin for using National Instruments DAQ devices as digitizers with 
[Dirigo](https://dirigo.readthedocs.io/).


## Supported hardware

NI X-Series and S-Series DAQ devices for analog acquisition and photon counting in 
galvo–galvo scanning workflows.

## Installation

Install a version of 
[NI-DAQmx](https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html/)
that supports your DAQ device and Windows version. Open NI Measurement & Automation 
Explorer (NI MAX) and verify that it recognizes the device.

With your Dirigo environment active, run:

```bat
pip install dirigo-ni-digitizer
```


## Configuration

Add the following entry to `system_config.toml`. If your DAQ has a different name in 
NI MAX, replace `Dev1` here and in the profile below.

```toml
[digitizer]
type = "ni"
device_name = "Dev1"
```

Save the following example as `default.toml` in the `digitizer` folder inside your Dirigo 
settings directory. This profile configures two analog inputs, `ai0` and `ai1`, each with 
a sample rate of 100 kS/s. Keep in mind that on X series cards are multiplexed-input 
devices, and are subject to a maximum aggregate sample rate.

```toml
[[channels]]
channel = "Dev1/ai0"
enabled = true
inverted = false
coupling = "dc"
impedance = "1 MΩ"
input_range = "±1 V"

[[channels]]
channel = "Dev1/ai1"
enabled = true
inverted = false
coupling = "dc"
impedance = "1 MΩ"
input_range = "±1 V"

[sample_clock]
source = "internal"
rate = "100 kS/s"
edge = "rising"

[trigger]
source = "internal"
slope = "rising"
```

In your acquisition specification, set `digitizer_profile` to `"default"`, the profile 
filename without the `.toml` extension.


## Legal Disclaimer
This library is provided "as is" without any warranties, express or implied, including but not limited to the implied warranties of merchantability, fitness for a particular purpose, or non-infringement. The authors are not responsible for any damage to hardware, data loss, or other issues arising from the use or misuse of this library. Users are advised to thoroughly test this library with their specific hardware and configurations before deployment.

This library depends on the NI-DAQmx API and its associated drivers, which must be installed and configured separately. This library interacts with the NI-DAQmx API through the officially supported [nidaqmx Python library](https://nidaqmx-python.readthedocs.io/). Compatibility and performance depend on the proper installation and operation of these third-party components.

This library is an independent implementation based on publicly available documentation from National Instruments. It is not affiliated with, endorsed by, or officially supported by National Instruments.

Use this library at your own risk. Proper operation of hardware and compliance with applicable laws and regulations is the sole responsibility of the user.

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


## Funding

Development of Dirigo has been supported in part by the National Cancer Institute of the National Institutes of Health under award numbers K99CA307867 and R01CA249151.

The content of this repository is solely the responsibility of the authors and does not necessarily represent the official views of the National Institutes of Health.
