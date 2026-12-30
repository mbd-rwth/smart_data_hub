[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17939847.svg)](https://doi.org/10.5281/zenodo.17939847) [![github repo badge](https://img.shields.io/badge/github-repo-000.svg?logo=github&labelColor=gray&color=blue)](https://github.com/mbd-rwth/smart_data_hub) [![github license badge](https://img.shields.io/github/license/mbd-rwth/smart_data_hub)](https://github.com/mbd-rwth/smart_data_hub) [![Documentation Status](https://readthedocs.org/projects/smart_data_hub/badge/?version=latest)](https://smart-data-hub.readthedocs.io/en/latest/?badge=latest) [![build](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/build.yml/badge.svg)](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/build.yml) [![cffconvert](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/cffconvert.yml/badge.svg)](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/cffconvert.yml) [![link-check](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/link-check.yml/badge.svg)](https://github.com/mbd-rwth/smart_data_hub/actions/workflows/link-check.yml)

# Smart Data Hub


Welcome to the smart data hub repository, developed by the [Methods for Model-based Development in Computational Engineering](https://www.mbd.rwth-aachen.de/) (MBD) and 
[Geophysical Imaging and Monitoring](https://www.gim.rwth-aachen.de/) (GIM) groups at RWTH Aachen University. The smart 
data hub is a product of the '[Smart-Monitoring](https://www.mbd.rwth-aachen.de/go/id/sxklc?lidx=1#aaaaaaaaaasxkoh)' project, 
which aims to provide innovative solutions in data-integrated simulation studies. The Smart Data Hub bridges existing research limitations to enable efficient data compilation for specific simulations while incorporating uncertainty quantification. It is capable of providing reliable, reproducible output for data-driven decision-making processes.

## Installation
To install smart_data_hub from GitHub repository, do:

```console
git clone git@github.com:mbd-rwth/smart_data_hub.git
cd smart_data_hub
python -m pip install .
```

## Data Hub Architecture
The data-hub consists of a dataset integrated with a Graphic User Interface (GUI).
1. **Dataset**: It provides material properties along with their uncertainty margins and sensible defaults 
in YAML files. All relevant files can be found in the [`dataset`](./src/smart_data_hub/dataset/README.md) directory. We provide the static dataset in [Zenodo](https://doi.org/10.5281/zenodo.19886769).
### Exporting Site Data

Use `export_data.py` to extract data for a specific site and model configuration. The script reads a YAML configuration file that specifies which site to extract, sampling behavior, units to merge, and geometry.

#### Site Configuration File Format 

| Field | Description                                                                                                                                                                                                                                                                                              |
|---|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `site_name` | Identifier for the candidate site (e.g., `DE_South_Claystone`).                                                                                                                                                                                                                                          |

##### Optional fields

| Field                            | Description                                                                                                                                                                                                               | Default behavior if omitted                                                      |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| `sampling_functions_by_property` | Maps a property name to the probability distribution function used when sampling/merging its values. Supported functions: `generate_lognorm`, `generate_PERT`, `generate_truncnorm`, `generate_uniform`, `generate_norm`. | If a property is not listed here, truncated normal distribution is used instead. Intrinsic permeability and electrical resistivity get a log-normal distribution fitted on a log10 scale instead (see the note below). |
| `tag_dict`                       | Dictionary of tags used to filter the source dataset. Keys are tag types (e.g., `location`, `agency`, `simplified_lithology`); values are lists of tag names to match. Tag names are case-sensitive. A tag name that matches no data of the site, e.g. a misspelled one, stops the export with an error that lists the tag names of the site. | None                                                                             |
| `merge_unit_rock_prop`           | Groups multiple detailed rock unit/sequence names into a single merged rock unit. Keys are the merged unit name; values are lists of the original rock unit names to combine under that name.                             | If no merging is provided — apply the provided merged rock units                 |
| `merge_unit_depth`               | Defines the top/bottom depth (in meters) for each merged rock unit boundary, used to build the site's stratigraphic geometry.                                                                                             | If no depth is provided - apply the provided depths for merged units             |


**Note:** 

1. `merge_unit_rock_prop` and `merge_unit_depth` are typically used together — `merge_unit_rock_prop` defines *which* rock units to combine, while `merge_unit_depth` defines *where* (at what depth) each merged unit's boundaries lie.

2. when rock units are merged, the entries of all of them are pooled. An entry that is listed in several of these rock units (the same dataset, with the same ID) is counted once for each rock unit it is listed in, so it has more weight in the merged value. The number of datasets in the description of a merged entry includes these copies, and the ID of each copy is listed.

3. a merged entry is made by sampling all datasets of a property and combining the samples. Intrinsic permeability and electrical resistivity span several orders of magnitude, so they are merged on a log10 scale. How the fields of a merged entry are calculated is described in [Merged and default entries](src/smart_data_hub/dataset/rock_property/README.md#merged-and-default-entries).

4. the automated merge is one of two options. It uses all available sources and one documented method, which keeps the result reproducible and reduces subjective choices. Where expert knowledge should guide the data preparation, users can instead select the entries of particular sources by filtering the table in the GUI, export them before merging with "Export Data" (CSV or YAML), and apply their own merging method. The source entries are also available as YAML files in the [`dataset`](./src/smart_data_hub/dataset/README.md) directory.

##### Output path

In addition, users must provide output paths for different data types.

| Path | Description                                                                                                                                                                                                                                                                 |
|------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `path_to_save_rock_yaml`     | Output directory for the merged rock property YAML files.                                                                                                                                                                                                                   | 
| `path_to_save_site_yaml`     | Output directory for the generated site YAML file.                                                                                                                                                                                                                          | 
| `path_to_save_site_geometry` | Output directory for the generated site geometry file.                                                                                                                                                                                                                      | 

#### Usage:
```
python -m smart_data_hub.export_data --config path/to/site_config.yaml \
    --path_to_save_rock_yaml output/path/to/rock_data \
    --path_to_save_site_yaml output/path/to/site_data \
    --path_to_save_site_geometry output/path/to/geometry
```

#### Example
```yaml
site_name: DE_Crystalline

tag_dict:
  location: 
    - Baden-Wuerttemberg

# optional 
sampling_functions_by_property: # we support generate_lognorm, generate_PERT, generate_truncnorm, generate_uniform, generate_norm
  electrical_resistivity: generate_lognorm
  intrinsic_permeability: generate_lognorm

# optional
merge_unit_rock_prop:
  Quaternary: [Quaternary]
  Muschelkalk: [Muschelkalk]
  Buntsandstein: [Buntsandstein]
  Zechstein: [Zechstein_Rocksalt, Zechstein_Potash, Zechstein_Anhydrite]
  Host_rock: [Granite]
  basement: [Granite]

# optional
merge_unit_depth: 
  Quaternary_top:
    value: 0.0
    value_min: -10.0
    value_max: 10.0
    sampling_function: generate_uniform
  Quaternary_bottom: 
    value: -50.0
    value_min: -60.0
    value_max: -40.0
    sampling_function: generate_uniform
  Muschelkalk_bottom: 
    value: -100.0
    value_min: -110.0
    value_max: -90.0
    sampling_function: generate_uniform
  Buntsandstein_bottom: 
    value: -400.0
    value_min: -415.0
    value_max: -385.0
    sampling_function: generate_uniform
  Zechstein_bottom: 
    value: -1000.0
    value_min: -1025.0
    value_max: -975.0
    sampling_function: generate_uniform
  Host_rock_bottom: 
    value: -1175.0
    value_min: -1200.0
    value_max: -1150.0
    sampling_function: generate_uniform
  basement_bottom: 
    value: -1800.0
    value_min: -1900.0
    value_max: -1700.0
    sampling_function: generate_uniform
```

##### Running the script

```
python -m smart_data_hub.export_data \
--config ./communication_sdh/input/config_DE_South_Claystone_Germany.yaml \
--path_to_save_rock_yaml output/DE_South_Claystone_Germany/rock_data \
--path_to_save_site_yaml output/DE_South_Claystone_Germany/site_data \
--path_to_save_site_geometry output/DE_South_Claystone_Germany/geometry
```

2. **GUI**: It was developed with [Plotly Dash](https://dash.plotly.com/) —a web-based application for interactive visualization. 
Simply run the following script:

```bash
python -m smart_data_hub.SmartGUI
```

It will then start a local flask server.
The GUI displays three sections:
   * Geomodel: provides a 3D structural geomodel for each site.
   * Chronostratigraphic chart & table: The chart indicates geological formation time of each stratum. The table provides information on rock properties.
   * Processing functions: enables customized scenarios by filtering data in the table, provides uncertainty distributions for each value via the "Merge data" button, and adds sensible defaults when data is missing via the "Add Default" button.  All relevant code can be found in the [`src`](./src)directory.
  
The following screenshot shows the GUI for the Buntsandstein layer at the DE_Rocksalt site. The highlighted, non-grey layer on the left-hand side is the currently selected layer, and the data table on the right-hand side shows the data after merging and adding default values.
![](SDH_GUI.png)

## Credits
The authors of this project are [@CQ-QianChen](https://github.com/CQ-QianChen), [@ninomenzel1](https://github.com/ninomenzel1) and 
[@mboxberg](https://github.com/mboxberg).

## License
`smart_data_hub` is released under the MIT License. See [LICENSE](LICENSE) file for details.
