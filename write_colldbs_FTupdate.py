import argparse
import json
import re
import numpy as np
import yaml

import xtrack as xt

parser = argparse.ArgumentParser()
parser.add_argument(
    "colldb_ft",
    type=str,
    help="path to flat-top colldb yaml file to be updated"
)
parser.add_argument(
    "colldb_eol",
    type=str,
    help="path to end-of-levelling colldb yaml file"
)
parser.add_argument(
    "cycle_info",
    type=str,
    help="path to cycle info yaml file"
)


FAMILIES = ["TCT15", "TCT2", "TCT8", "TCLP"]
GAP_DECIMALS = 2


def get_sigma(tw, name, angle, emittance):
    """Beam size [m] in the collimator plane at its upstream face (the xcoll default)."""
    beta_gamma = tw.beta0 * tw.gamma0
    sigma_x = np.sqrt(tw["betx", name] * float(emittance["x"]) / beta_gamma)
    sigma_y = np.sqrt(tw["bety", name] * float(emittance["y"]) / beta_gamma)
    angle = np.deg2rad(angle)
    return np.sqrt((sigma_x * np.cos(angle))**2 + (sigma_y * np.sin(angle))**2)


def find_entry(text, name):
    """Find the (uncommented) one-line entry of a collimator that uses a family.

    Groups: 1) everything up to and including the family, 2) family, 3) the other settings
    """
    pattern = rf"^([ \t]*{re.escape(name)}:[ \t]*\{{[ \t]*<<:[ \t]*\*(\w+))([^}}\n]*)\}}"
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one entry with a family for {name}, found {len(matches)}")
    return matches[0]


def set_gap(text, name, gap):
    """Set the gap of one collimator in the yaml text, keeping comments, families and formatting."""
    entry = find_entry(text, name)
    start, _, settings = entry.groups()
    gap_str = f"gap: {gap:.{GAP_DECIMALS}f}"
    settings, n_replaced = re.subn(r"\bgap:\s*[^,\s]+", gap_str, settings)
    if n_replaced == 0:
        settings = f", {gap_str}{settings}"
    return text[:entry.start()] + start + settings + "}" + text[entry.end():]


def main():
    args = parser.parse_args()
    colldb_ft_file = args.colldb_ft
    colldb_eol_file = args.colldb_eol
    cycle_info_file = args.cycle_info

    with open(cycle_info_file) as stream:
        cycle_info = yaml.safe_load(stream)

    k_eol = list(cycle_info["levelling"].keys())[-1]
    line_eol_url = cycle_info["levelling"][k_eol]["line"]
    optics_eol_url = cycle_info["levelling"][k_eol]["optics"]
    setting_eol_url = cycle_info["levelling"][k_eol]["settings"]

    lhc_eol = xt.load(line_eol_url)
    lhc_eol.vars.load(optics_eol_url)
    lhc_eol.vars.load(setting_eol_url)
    lhc_eol.new_particle("beam1", mass0=938272046.0, q0=1, p0c="p0c")
    lhc_eol.b1.set_particle_ref("beam1")
    lhc_eol.new_particle("beam2", mass0=938272046.0, q0=1, p0c="p0c")
    lhc_eol.b2.set_particle_ref("beam2")
    # reverse=False: otherwise names in B2 refer to the downstream face
    tw_eol = {
        "b1": lhc_eol.b1.twiss(reverse=False),
        "b2": lhc_eol.b2.twiss(reverse=False),
    }

    k_ft = list(cycle_info["ramp"].keys())[-1]
    line_ft_url = cycle_info["ramp"][k_ft]["line"]
    optics_ft_url = cycle_info["ramp"][k_ft]["optics"]
    setting_ft_url = cycle_info["ramp"][k_ft]["settings"]

    lhc_ft = xt.load(line_ft_url)
    lhc_ft.vars.load(optics_ft_url)
    lhc_ft.vars.load(setting_ft_url)
    lhc_ft.new_particle("beam1", mass0=938272046.0, q0=1, p0c="p0c")
    lhc_ft.b1.set_particle_ref("beam1")
    lhc_ft.new_particle("beam2", mass0=938272046.0, q0=1, p0c="p0c")
    lhc_ft.b2.set_particle_ref("beam2")
    # reverse=False: otherwise names in B2 refer to the downstream face
    tw_ft = {
        "b1": lhc_ft.b1.twiss(reverse=False),
        "b2": lhc_ft.b2.twiss(reverse=False),
    }

    with open(colldb_ft_file) as stream:
        text_ft = stream.read()
    colldb_ft = yaml.safe_load(text_ft)
    with open(colldb_eol_file) as stream:
        colldb_eol = yaml.safe_load(stream)

    print(f"{'collimator':<16}{'family':<8}{'EOL [sigma]':>12}{'half-gap [mm]':>15}"
          f"{'old FT [sigma]':>16}{'new FT [sigma]':>16}")
    for beam in ["b1", "b2"]:
        for name, coll_ft in colldb_ft["collimators"][beam].items():
            family = find_entry(text_ft, name).group(2)
            if family not in FAMILIES:
                continue

            coll_eol = colldb_eol["collimators"][beam][name]
            gap_eol = coll_eol["gap"]
            if gap_eol is None:
                raise ValueError(f"{name} has no gap in {colldb_eol_file}, cannot calculate its mm setting")

            sigma_eol = get_sigma(tw_eol[beam], name, coll_eol["angle"], colldb_eol["emittance"])
            sigma_ft = get_sigma(tw_ft[beam], name, coll_ft["angle"], colldb_ft["emittance"])
            jaw = gap_eol * sigma_eol  # half-gap in m, relative to the closed orbit
            gap_ft = jaw / sigma_ft

            text_ft = set_gap(text_ft, name, gap_ft)
            print(f"{name:<16}{family:<8}{gap_eol:>12.2f}{jaw * 1e3:>15.3f}"
                  f"{coll_ft['gap']!s:>16}{gap_ft:>16.{GAP_DECIMALS}f}")

    # Only written once all the gaps have been calculated successfully
    with open(colldb_ft_file, "w") as stream:
        stream.write(text_ft)
    print(f"Updated {colldb_ft_file}")


if __name__ == "__main__":
    main()
