from digit_recognition.app import HandwrittenDigitRecognitionApp
from digit_recognition.config import build_config_from_cli


def main() -> None:
    config = build_config_from_cli()
    app = HandwrittenDigitRecognitionApp(config)
    app.run()


if __name__ == "__main__":
    main()
