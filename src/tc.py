import numpy as np 
import pandas as pd 
from tc_python import *
import argparse
import json
from itertools import combinations


class calc():
    """
    This class wraps Thermo-Calc operations and exposes:
      - Equilibrium phase calculations
      - Confidence scoring (based on assessed ternaries in the database)
      - Downstream scoring used for model evaluation

    INPUT:
        globalcomp : dict
            Dictionary mapping element symbols → mole fractions.
            Represents the combined composition provided by an external model.

    OUTPUT ATTRIBUTES:
        self.df : DataFrame
            Long-form Thermo-Calc equilibrium results
        self.confidence_score : float
            Confidence metric based on database coverage
        self.scoring_df : DataFrame
            Processed metrics used for ranking materials
    """

    def __init__(self, globalcomp):
        """Store the global composition as a dictionary."""
        self.globalcomp = globalcomp

    def ThermoCalc(self, database='TCHEA7'):
        """
        Run Thermo-Calc equilibrium calculations and record phase information.

        Parameters
        ----------
        database : str
            Thermo-Calc database to use (default: TCHEA7).

        Results stored to self.df:
            - Global composition
            - Temperature
            - Phase name
            - Phase fraction
            - Lattice parameter (for BCC/B2)
            - Ordering state (0 = disordered BCC, 1 = ordered B2)
            - Phase composition dictionary
        """

        # Temperature schedule with denser sampling at high T
        self.Temps = np.append(
            np.array([100, 500, 800, 900, 1000]) + 273.15,
            np.arange(1100, 2050, 50) + 273.15
        )

        phaselist = []

        with TCPython() as session:
            elements = list(self.globalcomp.keys())
            system = session.select_database_and_elements(database, elements).get_system()
            calc = system.with_single_equilibrium_calculation(False, elements)

            for temp in self.Temps:
                try:
                    calc.set_condition('P', 100000)
                    calc.set_condition('T', temp)

                    for element in elements:
                        calc.set_condition(f"N({element})", self.globalcomp[element])

                    result = calc.calculate()
                    stablephases = result.get_stable_phases()

                    for phase in stablephases:
                        is_ordered = np.nan
                        a = np.nan

                        phasequantity = result.get_value_of(
                            ThermodynamicQuantity.mole_fraction_of_a_phase(phase)
                        )

                        # Phase composition dictionary
                        phasecomposition = {
                            el: result.get_value_of(
                                ThermodynamicQuantity.composition_of_phase_as_mole_fraction(phase, el)
                            )
                            for el in elements
                        }

                        # Identify BCC/B2 and compute lattice parameter
                        if 'BCC_B2' in phase:
                            molar_volume = result.get_value_of(f"VM({phase})")
                            a = ((molar_volume * 2 / 6.022e23)**(1/3)) * 1e10

                            # Ordered vs disordered
                            site_diff = abs(
                                result.get_value_of(f"Y({phase}, {elements[0]}#1)") -
                                result.get_value_of(f"Y({phase}, {elements[0]}#2)")
                            )
                            is_ordered = int(site_diff > 0.05)

                        phaselist.append({
                            "Global Composition": self.globalcomp,
                            "Temperature": temp,
                            "Phase": phase,
                            "Quantity": phasequantity,
                            "IsOrdered": is_ordered,
                            "LatticeParameter": a,
                            "PhaseComposition": phasecomposition
                        })

                except Exception as e:
                    phaselist.append({
                        "Global Composition": self.globalcomp,
                        "Temperature": temp,
                        "Phase": np.nan,
                        "Quantity": np.nan,
                        "IsOrdered": np.nan,
                        "LatticeParameter": np.nan,
                        "PhaseComposition": np.nan
                    })

        self.df = pd.DataFrame(phaselist)

    def confidence(self):
        """
        Compute a confidence metric based on whether ternary combinations
        of the input elements are present in the Thermo-Calc database.

        The score rewards critically assessed systems, partially rewards
        tentatively assessed systems, and penalizes unassessed combinations.
        """

        crit = pd.read_csv('./tchea7-criticalassessedternaries.csv')
        tent = pd.read_csv('./tchea7-tentativeassessedternaries.csv')
        all_ternaries = pd.concat([crit, tent]).reset_index()

        def check_elements_in_df(df, combo):
            combo_set = set(combo)
            for _, row in df.iterrows():
                row_set = {row['Element1'], row['Element2'], row['Element3']}
                if row_set == combo_set:
                    return True
            return False

        elements = list(self.globalcomp.keys())

        if len(elements) <= 2:
            self.confidence_score = 1.0
            return

        alloy_ternaries = list(combinations(elements, 3))
        self.alloy_ternaries = alloy_ternaries

        tent_hits = sum(check_elements_in_df(tent, t) for t in alloy_ternaries)
        crit_hits = sum(check_elements_in_df(crit, t) for t in alloy_ternaries)

        self.tent_assessed = tent_hits
        self.crit_assessed = crit_hits

        self.confidence_score = (
            (crit_hits / len(alloy_ternaries)) +
            0.5 * (tent_hits / len(alloy_ternaries)) -
            (len(alloy_ternaries) - crit_hits - tent_hits)
        )

    def scoring(self):
        """
        Compute phase-based metrics relevant to downstream ranking:
            - Phase presence: BCC, B2, both, or neither
            - Phase quantities
            - Lattice mismatch (as coherency metric)
        Stores results in self.scoring_df
        """

        bccs = self.df[(self.df['Phase'].str.contains('BCC_B2')) & (self.df['IsOrdered'] == 0)]
        b2s = self.df[(self.df['Phase'].str.contains('BCC_B2')) & (self.df['IsOrdered'] == 1)]

        scoring_list = []
        valid_temps = self.df.dropna(subset=['Phase']).Temperature.unique()

        for temp in valid_temps:
            is_bcc = len(bccs[bccs.Temperature == temp]) > 0
            is_b2 = len(b2s[b2s.Temperature == temp]) > 0

            amount_bcc = sum(bccs[bccs.Temperature == temp].Quantity) if is_bcc else np.nan
            amount_b2 = sum(b2s[b2s.Temperature == temp].Quantity) if is_b2 else np.nan

            status = (
                "BCC+B2" if is_bcc and is_b2 else
                "BCC" if is_bcc else
                "B2" if is_b2 else
                "No BCC or B2"
            )

            a_bcc = np.mean(bccs[bccs.Temperature == temp].LatticeParameter) if is_bcc else np.nan
            a_b2 = np.mean(b2s[b2s.Temperature == temp].LatticeParameter) if is_b2 else np.nan

            mismatch = (2 * (a_b2 - a_bcc) / (a_b2 + a_bcc)) if (is_bcc and is_b2) else np.nan

            scoring_list.append({
                "Temperature": temp,
                "Phases": status,
                "QuantBCC": amount_bcc,
                "QuantB2": amount_b2,
                "TotalBCCandB2": (
                    (amount_bcc if not np.isnan(amount_bcc) else 0) +
                    (amount_b2 if not np.isnan(amount_b2) else 0)
                ),
                "LatticeMismatch": mismatch,
                "BCC_Output": bccs[bccs.Temperature == temp].PhaseComposition.to_list() if is_bcc else np.nan,
                "B2_Output": b2s[b2s.Temperature == temp].PhaseComposition.to_list() if is_b2 else np.nan
            })

        self.scoring_df = pd.DataFrame(scoring_list)


def main():
    parser = argparse.ArgumentParser(description="Run Thermo-Calc with a specified global composition.")
    parser.add_argument("globalcomp", type=str, help="JSON string representing element→fraction mapping.")

    args = parser.parse_args()

    try:
        globalcomp_dict = json.loads(args.globalcomp)
        if not isinstance(globalcomp_dict, dict):
            raise ValueError("Input must decode to a dictionary.")

        calc_obj = calc(globalcomp_dict)
        calc_obj.ThermoCalc()

        print(calc_obj.df)

        calc_obj.scoring()
        print(calc_obj.scoring_df)

        calc_obj.confidence()
        print("Confidence Score:", calc_obj.confidence_score)

    except json.JSONDecodeError:
        print("Invalid JSON. Example: '{\"Fe\": 0.5, \"Ni\": 0.5}'")
    except Exception as e:
        print("Error:", e)


if __name__ == "__main__":
    main()
