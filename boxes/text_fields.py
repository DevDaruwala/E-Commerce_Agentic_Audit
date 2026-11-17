"""More text for the embedding (an input idea for the network).

Today the embedded text is: category + product + description. A new listing would also have a
product NAME, a BRAND and a COUNTRY OF ORIGIN, so we try them as extra words:

  with_name     category. product. name. description
  with_details  category. product. name. brand. country of origin. description

NOT used, on purpose (they describe the ALERT, not the product, so a new listing would not have
them, and some would leak the answer): the risk text, standard_codes, notifying_country, barcode,
batch_number, case number.

The numbers are made with the same frozen bge model (nothing is trained here) and saved in
data/experiments/text_fields/, apart from the original embeddings. The library and dev are read only.
Run it with:  python -m boxes.text_fields
"""
from pathlib import Path

import numpy as np

from boxes.preprocessing import DATA_DIR
from boxes.probes import BGE, load_dev, load_library
from boxes.similar_alerts import embed_texts

FOLDER = DATA_DIR / "experiments" / "text_fields"
FIELDS = {
    "with_name": ("category", "product", "name", "description"),
    "with_details": ("category", "product", "name", "brand", "country_of_origin", "description"),
}


def make_text(alert: dict, fields: tuple[str, ...]) -> str:
    """Join the filled fields with ". ", in the given order. A missing field is just left out.

    Example: Toys, Soft toy, name "Turtle", brand None, ... -> "Toys. Soft toy. Turtle. Soft cuddly toy."
    """
    parts = []
    for field in fields:
        value = alert.get(field)
        if value is not None and str(value).strip():
            text = str(value).strip()
            parts.append(text if text.endswith((".", "!", "?")) else text + ".")
    return " ".join(parts)


def embed_variant(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Embed the library and dev with the frozen bge, for one text version. Saves and returns both."""
    fields = FIELDS[name]
    library, dev = load_library(), load_dev()
    library_numbers = embed_texts([make_text(a, fields) for a in library], BGE)
    dev_numbers = embed_texts([make_text(a, fields) for a in dev], BGE)
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.save(FOLDER / f"{name}_library.npy", library_numbers)
    np.save(FOLDER / f"{name}_dev.npy", dev_numbers)
    return library_numbers, dev_numbers


def load_variant(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The saved numbers of a text version: (library numbers, dev numbers), in library and dev order."""
    return np.load(FOLDER / f"{name}_library.npy"), np.load(FOLDER / f"{name}_dev.npy")


if __name__ == "__main__":
    for variant in FIELDS:
        library_numbers, dev_numbers = embed_variant(variant)
        print(variant, "| library", library_numbers.shape, "| dev", dev_numbers.shape)
    example = load_library()[100]
    for variant, fields in FIELDS.items():
        print(f"\n{variant}: {make_text(example, fields)}")
