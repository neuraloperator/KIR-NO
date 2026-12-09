# this generates the split from the dataset provided split
import csv
import json
import os


def process(split: str):
    with open(f"{os.environ['SKMTEA_ROOT']}/annotations/v1.0.0/{split}.json", "r") as f:
        data = json.load(f)  # type: ignore
        out_data = [["id", "file_name", "scan_id", "subject_id"]]

        images: list[dict[str, str]] = data["images"]
        for image in images:
            out_data.append(
                [image["id"], image["file_name"], image["scan_id"], image["subject_id"]]
            )

    os.makedirs("data/splits", exist_ok=True)
    with open(f"data/splits/{split}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(out_data)


process("train")
process("val")
process("test")
