"""Airfoil mesh to Mach number on the Geo-FNO split with D-SENO."""

from experiments.operators.geometry import AIRFOIL, parse_geometry_args, run_geometry


def parse_args(argv=None):
    return parse_geometry_args(__file__, argv)


def run(args):
    return run_geometry(AIRFOIL, args)


if __name__ == "__main__":
    run(parse_args())
