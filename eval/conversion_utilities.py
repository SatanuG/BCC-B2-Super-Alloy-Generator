from typing import Dict
from pymatgen.core import Composition


def compute_master_composition(
    bcc_formula: str,
    b2_formula: str,
    b2_volume_percent: float,
) -> Dict[str, float]:
    """Compute overall alloy composition from BCC, B2, and B2 volume fraction."""
    # Parse compositions into element → amount
    bcc_comp = Composition(bcc_formula).get_el_amt_dict()
    b2_comp = Composition(b2_formula).get_el_amt_dict()

    # Normalize to per-phase fractions
    bcc_total = sum(bcc_comp.values())
    b2_total = sum(b2_comp.values())

    bcc_frac = {el: amt / bcc_total for el, amt in bcc_comp.items()}
    b2_frac = {el: amt / b2_total for el, amt in b2_comp.items()}

    # Phase volume fractions
    b2_frac_vol = b2_volume_percent / 100.0
    bcc_frac_vol = 1.0 - b2_frac_vol

    # Combine element fractions weighted by phase volume
    all_elements = set(bcc_frac.keys()).union(b2_frac.keys())
    master_comp = {
        el: bcc_frac_vol * bcc_frac.get(el, 0.0) + b2_frac_vol * b2_frac.get(el, 0.0)
        for el in all_elements
    }

    # Convert to percentages
    master_comp_percent = {
        el: round(frac * 100.0, 2) for el, frac in master_comp.items()
    }
    return master_comp_percent
