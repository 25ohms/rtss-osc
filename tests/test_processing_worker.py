import time

import numpy as np

from rtss_osc.io.osc_sender import SimpleOscClient
from rtss_osc.processing.worker import ProcessingWorker


def test_worker_processes_block():
    block_size = 1024
    sample_rate = 8000
    audio_block = np.random.randn(block_size, 2).astype(np.float32)
    results = []

    worker = ProcessingWorker(
        osc=SimpleOscClient(),
        stem_labels=["vocals", "drums", "bass", "other"],
        model=None,
        model_device="cpu",
        use_model=False,
        stream_rate=sample_rate,
        queue_len=2,
        verbose=False,
        result_callback=lambda stems: results.append(stems),
    )

    worker.start()
    try:
        worker.enqueue(audio_block)
        worker.queue.join()
    finally:
        worker.stop()

    assert results, "ProcessingWorker did not produce any stems"
    stems_np = results[0]
    assert stems_np.shape[0] == 4
    assert stems_np.shape[1] == 2
    assert stems_np.shape[2] == block_size
