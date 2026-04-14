from detector_logic import MixerDetector
import sys

detector = MixerDetector('mixer_lstm.pt')
test_hash = "bbefefd2f5da927a570213c8e98418ebdff4deebf48726ceabdd1ea58655f654"

print(f"Testing hash: {test_hash}")
try:
    result = detector.predict(test_hash)
    print("Result:", result)
except Exception as e:
    print("Error during prediction:", e)
    import traceback
    traceback.print_exc()
