This folder provides rock properties for each stratigraphic layer, including density, porosity, hydraulic conductivity, intrinsic permeability, specific heat capacity, thermal conductivity, P-wave velocity, S-wave velocity, and electrical resistivity, along with their uncertainty margins.  

## Structure of the YAML file 
The layout of the YAML files within these basis folders follows a specific structure:

If no value is provided for a specific entry field, then enter null.

```
field:
  source: STR                       # String with BibTeX key of data source.
  type: STR                         # String out of [scalar, dictionary, expression].
  value: VAL                        # A value of type float, integer, string, or dictionary.
  value_min: VAL                    # Minimum value.
  value_max: VAL                    # Maximum value.
  value_std: VAL                    # Standard deviation of the value.
  probability_distribution:
    sample_size: INT                # Number of samples to be drawn.
    sampled_data: LIST[VAL] or STR  # List of sampled data or a scipy.stats.rv_continuous().rvs() function.
  unit_str: STR                     # Standard string to indicate unit.
  unit_base: LIST(INT)              # An array of the form [ kg m s K A mol cd ] that gives the unit as the exponent of the SI basis units, e.g., m/s^2 is [0, 1, -2, 0, 0, 0, 0].
  variable_name: STR                # Function argument (e.g., temperature) (must be used if type is dictionary or expression).
  variable_unit_str: STR            # Standard string to indicate variable_unit.
  variable_unit_base: LIST(INT)     # See above (must be used if type is tabulated or expression).
  description: STR                  # Free text metadata.
  tag:
    agency: LIST[STR]               # List of agencies that provided the data.
    location: LIST[STR]             # List of locations where the data applies.
    simplified_lithology: LIST[STR] # List of simplified lithologies the data applies to.
    ID: STR                         # A unique ID for the data entry. It can be generated via the helper function: ../../src/generate_id.py.           
``` 

The ID is made from all fields of the entry except the `random_state` argument in `sampled_data`. Merged and default entries are sampled with a `random_state` derived from their ID (the last 8 hex digits of the ID read as a number, see `seed_from_id` in ../../generate_id.py), so each entry has its own seed and the samples of different entries are independent.

## Merged and default entries

Entries written by the merge (the merged entries of an export and the default entries in `default/`) are made from the combined samples of all merged datasets:
- `value_std`, `value_min` and `value_max` are the standard deviation, minimum and maximum of the samples. `value` is their mean. For intrinsic permeability and electrical resistivity with their default distribution, a log-normal distribution fitted to the samples on a log10 scale, `value` is the median of that distribution instead.
- `sampled_data` is the distribution chosen to sample the entry, built from these numbers above. How a distribution uses its parameters is part of its definition, so its own mean and standard deviation can differ from `value` and `value_std`:
  - Truncated normal (the default): `value` and `value_std` describe the normal distribution before it is cut at `value_min` and `value_max`.
  - Log-normal of intrinsic permeability and electrical resistivity: `value` is its median, and it has no upper limit.
  - PERT: the distribution peaks at `value` (its mode). Its mean is (`value_min` + 4·`value` + `value_max`)/6.
  - Log-normal of other properties: its mean and standard deviation are `value` and `value_std`, and it has no upper limit.

### Intrinsic permeability and electrical resistivity

Intrinsic permeability and electrical resistivity span several orders of magnitude, so they are merged on a log10 scale (hydraulic conductivity is converted to intrinsic permeability first):
- A range (`value_min` and `value_max`) is sampled uniformly in log10, and a value with a range from a PERT distribution in log10. A range that starts at 0 is sampled on a linear scale, because 0 has no log10 value.
- A single value without `value_std` is the median of a log-normal distribution, cut at `value_min` or `value_max` if given.
- A value with `value_std` is used as mean and standard deviation, as for the other properties.
- Only positive samples are kept, and outliers are removed on their log10 values. A property whose values are all 0 can't be merged.
- The merged entry is a log-normal distribution fitted to the mean and standard deviation of the log10 values of the samples, unless `sampling_functions_by_property` in the site configuration file sets a function other than `generate_lognorm` for the property. Its `value` is the median of that distribution.
