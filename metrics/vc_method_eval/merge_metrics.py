import argparse

from common import merge_metric_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, required=True)
    args = parser.parse_args()
    per_path, agg_path, json_path = merge_metric_files(
        outdir=args.outdir,
        metric_files=[
            "metric_effect.csv",
            "metric_de.csv",
            "metric_pathway.csv",
            "metric_mmd.csv",
        ],
    )
    print(per_path)
    print(agg_path)
    print(json_path)


if __name__ == "__main__":
    main()
