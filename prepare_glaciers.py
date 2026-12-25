"""Fetch the Uinta inventory from the provider and reconstruct the 23 study outlines."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
SOURCE = "inputs/mountain-constraints-v1/sources/paleoglacier-uinta.geojson"
OUTLINES = "inputs/uniform-precipitation-western-v1/inputs/targets.gpkg"
SITES = "inputs/glaciers.csv"
QUERY = (
    "https://services3.arcgis.com/hDXM0jVzBTOKdR4i/arcgis/rest/services/"
    "Western_US_Paleoglacier_Outlines/FeatureServer/0/query?"
    + urlencode(
        dict(
            f="geojson",
            where="1=1",
            geometry="-111.3,40.4,-109.4,41.2",
            geometryType="esriGeometryEnvelope",
            inSR=4326,
            outSR=4326,
            outFields="*",
            returnGeometry="true",
            spatialRel="esriSpatialRelIntersects",
        )
    )
)

# Measured on the original two files identified by byte hashes in checksums.sha256.
FEATURES_SHA = "cdfb93ed24247361bd9c144fff956286d09037df17a0f178cd1c327594f84942"
SHAPES_SHA = "0661fbd9668a85391683de8b5b59fdbbf3c39cbc85b0595d1b78a104c909854a"


def features_digest(path):
    # The service changes feature order between otherwise identical downloads.
    data = json.loads(path.read_bytes())
    if len(data.get("features", [])) != 56:
        raise ValueError("Expected the 56 Uinta features in the original inventory.")
    data["features"].sort(key=lambda f: f["id"])
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def shapes_digest(path):
    # GeoPackage headers contain creation times. Check every projected study
    # polygon with its ID instead, independent of ring order and sub-mm roundoff.
    import geopandas as gp
    import shapely

    table = gp.read_file(path, layer="outlines").set_index("target_id")
    if table.crs.to_epsg() != 32612 or not table.index.is_unique:
        raise ValueError("Expected unique target IDs and WGS 84 / UTM zone 12N.")
    digest = hashlib.sha256()
    for target in [*range(1, 16), *range(20, 28)]:
        shape = shapely.normalize(shapely.set_precision(table.geometry[target], 0.001))
        digest.update(f"{target}:".encode())
        digest.update(shapely.to_wkb(shape, byte_order=1))
    return digest.hexdigest()


def matches_inventory(key, path):
    if key == SOURCE:
        return features_digest(path) == FEATURES_SHA
    if key == OUTLINES:
        return shapes_digest(path) == SHAPES_SHA
    return False


def prepare(root, local=None):
    import geopandas as gp
    import pandas as pd
    import shapely

    catalog = root / SITES
    if not catalog.is_file():
        raise SystemExit("Extract the matching inputs archive before preparing glaciers.")
    expected = dict(
        line.split("  ", 1)[::-1] for line in (root / "checksums.sha256").read_text().splitlines()
    )
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != expected[SITES]:
        raise SystemExit("Site list differs from the release.")
    for key in (SOURCE, OUTLINES):
        if (root / key).exists() and not matches_inventory(key, root / key):
            raise SystemExit(f"Unexpected existing {key}. No files replaced.")
    if all((root / key).exists() for key in (SOURCE, OUTLINES)):
        print("Verified existing inventory and projected outlines.")
        return
    with TemporaryDirectory() as folder:
        source = Path(folder) / "uinta.geojson"
        output = Path(folder) / "targets.gpkg"
        if (root / SOURCE).exists() or local is not None:
            shutil.copyfile(root / SOURCE if (root / SOURCE).exists() else local, source)
        else:
            import requests

            response = requests.get(QUERY, timeout=90)
            response.raise_for_status()
            source.write_bytes(response.content)
        if not matches_inventory(SOURCE, source):
            raise SystemExit("The inventory changed. Supply a matching export with --geojson.")
        geo = gp.read_file(source).to_crs(32612).set_index("FID")
        sites = pd.read_csv(catalog)
        polygons = []
        for ids in sites.source_FIDs:
            selected = geo.loc[[int(fid) for fid in ids.split(",")]].geometry
            shape = shapely.union_all(selected)
            polygons.append(
                shapely.MultiPolygon([shape]) if shape.geom_type == "Polygon" else shape
            )
        gp.GeoDataFrame(sites, geometry=polygons, crs=32612).to_file(
            output, layer="outlines", driver="GPKG", index=False
        )
        if not matches_inventory(OUTLINES, output):
            raise SystemExit("Projected outlines disagree with the study. No files replaced.")
        for key, path in ((SOURCE, source), (OUTLINES, output)):
            dest = root / key
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as handle:
                    handle.write(path.read_bytes())
    print("Verified all 56 original features and the 23 projected study outlines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geojson", type=Path, help="Use an existing provider export offline.")
    prepare(ROOT, parser.parse_args().geojson)
