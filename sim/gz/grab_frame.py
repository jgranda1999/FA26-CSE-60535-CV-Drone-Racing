#!/usr/bin/env python3
"""Save one frame from the Gazebo race camera (run with system python3 after sourcing env.sh)."""
import sys, time
import numpy as np, cv2
from gz.transport import Node
from gz.msgs.image_pb2 import Image
got = {}
def cb(msg):
    if "img" not in got:
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        got["img"] = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
node = Node()
topic = sys.argv[2] if len(sys.argv) > 2 else "/race_camera"
node.subscribe(Image, topic, cb)
t0 = time.time()
while "img" not in got and time.time() - t0 < 30:
    time.sleep(0.1)
if "img" in got:
    cv2.imwrite(sys.argv[1], got["img"]); print("saved", sys.argv[1], got["img"].shape)
else:
    print("no image on", topic)
import os; sys.stdout.flush(); os._exit(0)
