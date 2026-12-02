import argparse
import json
import os
import re
import numpy as np
import yaml

import xtrack as xt

parser = argparse.ArgumentParser()
parser.add_argument(
    "cycle_info",
    type=str,
    help="path to cycle info yaml file"
)
parser.add_argument(
    "colldb_folder",
    type=str,
    help="path to folder where existing colldbs are found and where new ones will be saved"
)
parser.add_argument(
    "settings",
    type=str,
    help="`tight` or `relaxed`"
)

SKIP = [("ramp", 0), ("ramp", 17), ("levelling", 14)]
FAMILIES = ["TCT15", "TCT2", "TCT8", "TCLP"]
GAP_DECIMALS = 1
# A collimator only gets its own gap if, after rounding, it is further than this from the family gap [sigma]
GAP_TOLERANCE = 0.1
# Relative change below which beta* is considered constant between injection and flat top. The beta* from twiss has
# up to ~0.6% of matching noise, which must not be used as an interpolation variable (e.g. IP2, always at 10 m)
BETASTAR_RTOL = 0.01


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


def remove_gap(text, name):
    """Remove the gap of one collimator from the yaml text, such that the family gap is used."""
    entry = find_entry(text, name)
    start, _, settings = entry.groups()
    settings = re.sub(r",\s*gap:\s*[^,\s]+", "", settings)
    return text[:entry.start()] + start + settings + "}" + text[entry.end():]


def set_family_gap(text, family, gap):
    """Set the gap of a family in the yaml text."""
    pattern = rf"^([ \t]*-[ \t]*&{family}[ \t]*\{{[^}}\n]*?\bgap:[ \t]*)[^,\s]+"
    text, n_replaced = re.subn(pattern, rf"\g<1>{gap:.{GAP_DECIMALS}f}", text, flags=re.MULTILINE)
    if n_replaced != 1:
        raise ValueError(f"Expected exactly one gap for family {family}, found {n_replaced}")
    return text


def uses_family_gap(gap, family_gap):
    return abs(round(gap, GAP_DECIMALS) - family_gap) <= GAP_TOLERANCE + 1e-9


def choose_family_gap(gaps):
    """Rounded gap shared by the most collimators (the one closest to the median if there are several)."""
    candidates = sorted({round(gap, GAP_DECIMALS) for gap in gaps})
    return max(candidates, key=lambda candidate: (
        sum(uses_family_gap(gap, candidate) for gap in gaps), -abs(candidate - np.median(gaps))
    ))


def load_twiss(step_info):
    """Load the line, optics and settings of a step in the cycle and twiss both beams."""
    lhc = xt.load(step_info["line"])
    lhc.vars.load(step_info["optics"])
    lhc.vars.load(step_info["settings"])
    lhc.new_particle("beam1", mass0=938272046.0, q0=1, p0c="p0c")
    lhc.b1.set_particle_ref("beam1")
    lhc.new_particle("beam2", mass0=938272046.0, q0=1, p0c="p0c")
    lhc.b2.set_particle_ref("beam2")
    # reverse=False: otherwise names in B2 refer to the downstream face
    return {
        "b1": lhc.b1.twiss(reverse=False),
        "b2": lhc.b2.twiss(reverse=False),
    }


def get_betastar(tw, name, angle):
    """Beta* [m] in the plane of a collimator at the IP it belongs to, e.g. betx at IP5 for tctph.6l5.b1.

    Not read from the betxip* variables, as those don't include the telescopic part of the squeeze.
    """
    ip = re.search(r"[lr]([1258])\.b[12]$", name).group(1)
    if angle not in [0, 90]:
        raise ValueError(f"{name} is neither horizontal nor vertical (angle = {angle} deg)")
    return tw["betx" if angle == 0 else "bety", f"ip{ip}"]


def get_nsigma(coll, name, tw, emittance):
    """Gap of a collimator [sigma], calculated from its jaw [m] if only that is given (TCLPs at injection)."""
    if coll["gap"] is not None:
        return coll["gap"]
    if coll.get("jaw") is None:
        raise ValueError(f"{name} has neither a gap nor a jaw setting to interpolate from")
    return coll["jaw"] / get_sigma(tw, name, coll["angle"], emittance)


def rule_nonTCT(gamma_rel, nsigma_0, gamma_rel_0, nsigma_1, gamma_rel_1):
    return nsigma_0 + (nsigma_1 - nsigma_0) / (gamma_rel_1 - gamma_rel_0) * (gamma_rel - gamma_rel_0)


def rule_TCT(
    gamma_rel, betastar,
    nsigma_0, gamma_rel_0, betastar_0,
    nsigma_1, gamma_rel_1, betastar_1,
):
    if np.isclose(betastar_0, betastar_1, rtol=BETASTAR_RTOL, atol=0):
        # The formula below is 0/0, but as nsigma_10 = nsigma_0 and nsigma_01 = nsigma_1 the beta* weights drop out
        return nsigma_0 + (nsigma_1 - nsigma_0) / (gamma_rel_1 - gamma_rel_0) * (gamma_rel - gamma_rel_0)

    nsigma_10 = nsigma_0 * np.sqrt(betastar_1 / betastar_0)
    nsigma_01 = nsigma_1 * np.sqrt(betastar_0 / betastar_1)

    return (
        (betastar_1-betastar)/(betastar_1-betastar_0) * ((gamma_rel_1-gamma_rel)/(gamma_rel_1-gamma_rel_0)*nsigma_0 + 
                                                         (gamma_rel-gamma_rel_0)/(gamma_rel_1-gamma_rel_0)*nsigma_10) +
        (betastar-betastar_0)/(betastar_1-betastar_0) * ((gamma_rel_1-gamma_rel)/(gamma_rel_1-gamma_rel_0)*nsigma_01 + 
                                                         (gamma_rel-gamma_rel_0)/(gamma_rel_1-gamma_rel_0)*nsigma_1)
    )


def main():
    args = parser.parse_args()
    cycle_info_file = args.cycle_info
    colldb_folder = args.colldb_folder
    settings = args.settings
    if settings not in ["tight", "relaxed"]:
        raise ValueError(f"Unrecognised 'settings' input: {settings}. Must be 'tight' or 'relaxed'.")

    with open(cycle_info_file) as stream:
        cycle_info = yaml.safe_load(stream)

    k_ft = list(cycle_info["ramp"].keys())[-1]
    k_eol = list(cycle_info["levelling"].keys())[-1]
    tw_inj = load_twiss(cycle_info["ramp"][0])
    tw_ft = load_twiss(cycle_info["ramp"][k_ft])
    tw_eol = load_twiss(cycle_info["levelling"][k_eol])

    with open(os.path.join(colldb_folder, "CollDB_ramp0_t0.yaml")) as stream:
        text_inj = stream.read()
    colldb_inj = yaml.safe_load(text_inj)
    with open(os.path.join(colldb_folder, f"CollDB_ramp17_t1275_{settings}.yaml")) as stream:
        text_ft = stream.read()
    colldb_ft = yaml.safe_load(text_ft)
    with open(os.path.join(colldb_folder, f"CollDB_levelling14_t21000_{settings}.yaml")) as stream:
        text_eol = stream.read()
    colldb_eol = yaml.safe_load(text_eol)

    for stage, steps in cycle_info.items():
        for step, step_info in steps.items():
            if (stage, step) in SKIP:
                continue

            tw = load_twiss(step_info)

            # Calculate the gaps of all collimators, grouped by family
            gaps = {}
            for beam in ["b1", "b2"]:
                for name, coll_ft in colldb_ft["collimators"][beam].items():
                    coll_inj = colldb_inj["collimators"][beam][name]
                    coll_eol = colldb_eol["collimators"][beam][name]
                    family = find_entry(text_ft, name).group(2)

                    if stage == "ramp":
                        # Between injection and flat top: interpolate
                        if coll_inj["gap"] is None and coll_ft["gap"] is None:
                            continue  # not used, or at a fixed jaw position: stays as it is
                        nsigma_inj = get_nsigma(coll_inj, name, tw_inj[beam], colldb_inj["emittance"])
                        nsigma_ft = get_nsigma(coll_ft, name, tw_ft[beam], colldb_ft["emittance"])
                        gamma_inj, gamma, gamma_ft = (t[beam].gamma0 for t in [tw_inj, tw, tw_ft])
                        if family in FAMILIES:
                            betastar_inj, betastar, betastar_ft = (
                                get_betastar(t[beam], name, coll_ft["angle"]) for t in [tw_inj, tw, tw_ft]
                            )
                            gap = rule_TCT(
                                gamma, betastar,
                                nsigma_inj, gamma_inj, betastar_inj,
                                nsigma_ft, gamma_ft, betastar_ft,
                            )
                        else:
                            gap = rule_nonTCT(gamma, nsigma_inj, gamma_inj, nsigma_ft, gamma_ft)
                    elif family in FAMILIES:
                        # Between flat top and end of levelling: constant in mm at the end-of-levelling value
                        nsigma_eol = get_nsigma(coll_eol, name, tw_eol[beam], colldb_eol["emittance"])
                        jaw = nsigma_eol * get_sigma(tw_eol[beam], name, coll_eol["angle"], colldb_eol["emittance"])
                        gap = jaw / get_sigma(tw[beam], name, coll_ft["angle"], colldb_ft["emittance"])
                    else:
                        # Between flat top and end of levelling: constant in sigma
                        if coll_ft["gap"] != coll_eol["gap"]:
                            raise ValueError(f"{name} should be constant in sigma after flat top, but its gap is "
                                             f"{coll_ft['gap']} at flat top and {coll_eol['gap']} at end of levelling")
                        if coll_ft["gap"] is None:
                            continue  # not used, or at a fixed jaw position: stays as it is
                        gap = coll_ft["gap"]

                    gaps.setdefault(family, {})[name] = gap

            # The flat-top colldb is the template: apart from the gaps it is identical to the end-of-levelling one,
            # while the injection one has fixed TCLP jaws and is not specific to tight or relaxed settings
            text = text_ft
            n_individual = 0
            for family, family_gaps in gaps.items():
                family_gap = choose_family_gap(list(family_gaps.values()))
                text = set_family_gap(text, family, family_gap)
                for name, gap in family_gaps.items():
                    if uses_family_gap(gap, family_gap):
                        text = remove_gap(text, name)
                    else:
                        text = set_gap(text, name, gap)
                        n_individual += 1

            colldb_file = os.path.join(
                colldb_folder, f"CollDB_{stage}{step}_t{step_info['t']}_{settings}.yaml"
            )
            with open(colldb_file, "w") as stream:
                stream.write(text)
            print(f"Saved {colldb_file} ({n_individual} individual gaps)")


if __name__ == "__main__":
    main()
