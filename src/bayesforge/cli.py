import fire
from . import api


def main():
    fire.Fire(
        {
            k: getattr(api, k.replace("-", "_"))
            for k in "sample infer fit diagnose predict visualize benchmark compare".split()
        }
    )


if __name__ == "__main__":
    main()
