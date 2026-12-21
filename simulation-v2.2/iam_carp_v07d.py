"""V07D development-only sequential perception experiment."""
import sys
import iam_carp_v07c as c
from carp_v07d_skills import make_adapter
if __name__ == "__main__":
    if "--sequential-burst" in sys.argv:
        sys.argv.remove("--sequential-burst")
        c.make_adapter=make_adapter
    c.main()
