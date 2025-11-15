from mp_api.client import MPRester
from pymatgen.core.periodic_table import Element
import pandas as pd
import os
import mp_api

# Load API key from environment variable
API_KEY = os.environ.get("MP_KEY")
if not API_KEY:
    raise ValueError("MP_API_KEY not set in environment.")

# Define the list of TCHEA elements
TCHEA_ELEMENTS = [
    'Al', 'B', 'C', 'Co', 'Cr', 'Cu', 'Fe', 'Hf', 'Ir',
    'Mn', 'Mo', 'N', 'Nb', 'Ni', 'Re', 'Rh', 'Ru', 'Si',
    'Sn', 'Ta', 'Ti', 'V', 'W', 'Y', 'Zn', 'Zr'
]

# Define filter: compound must only contain TCHEA elements
def is_alloy(doc):
    try:
        count = 0
        for el in doc.elements:
            # print(el)
            if str(el) in TCHEA_ELEMENTS:
                count += 1
        
        if count>=2:
            return True

    except:
        return False

def fetch_alloys(max_entries=5000, output_csv="materials_alloys.csv"):
    with MPRester(API_KEY) as mpr:
        print("Querying MP for summary documents...")
        
        # Batched search using the `summary` endpoint
        # Requesting specific fields instead of all fields to avoid the error
        # Batched search using the `summary` endpoint
        # Reducing chunk_size as the large limit might be the issue
        # Batched search using the `summary` endpoint
        # Increasing num_chunks to explicitly handle batching

        # Reverting to mpr.summary.search with batching
        num_chunks = max_entries // 1000
        docs = mpr.materials.summary.search(num_chunks=num_chunks, chunk_size=1000, fields=["material_id", "formula_pretty", "elements", "energy_above_hull", "formation_energy_per_atom"])

        print(f"Total documents retrieved: {len(docs)}")

        # Filter to alloys (≥2 metallic elements)
        alloys = [doc for doc in docs if is_alloy(doc)]
        print(f"Total alloys found: {len(alloys)}")

        # Save to DataFrame
        df = pd.DataFrame([{
            "material_id": d.material_id,
            "formula": d.formula_pretty,
            "elements": d.elements,
            "e_above_hull": d.energy_above_hull,
            "formation_energy_per_atom": d.formation_energy_per_atom
        } for d in alloys])

        df.to_csv(output_csv, index=False)
        print(f"Saved alloys to: {output_csv}")

# Run the function
if __name__ == "__main__":
    fetch_alloys(max_entries=1000000)
