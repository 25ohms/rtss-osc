import time

from rtss_osc.io.osc_receiver import create_receiver
from rtss_osc.io.osc_sender import create_osc_client


def test_osc_send_receive_roundtrip():
    receiver = create_receiver(port=0)
    receiver.start()
    sender = create_osc_client(port=receiver.port)

    try:
        test_address = "/test/message"
        test_value = 123.456
        sender.send_message(test_address, test_value)

        deadline = time.time() + 2.0
        received = None
        while time.time() < deadline and received is None:
            received = receiver.get_message(timeout=0.1)

        assert received is not None, "No OSC message received"
        address, args = received
        assert address == test_address
        assert args[0] == test_value
    finally:
        receiver.stop()
        try:
            sender.close()
        except Exception:
            pass
