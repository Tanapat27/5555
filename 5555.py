import os
import time
from datetime import datetime

import cv2
import numpy as np


def ensure_packages():
	"""Check for required packages and give friendly hint if missing."""
	missing = []
	try:
		from ultralytics import YOLO  # noqa: F401
	except Exception:
		missing.append('ultralytics')
	try:
		import pyttsx3  # noqa: F401
	except Exception:
		missing.append('pyttsx3')
	try:
		import cv2  # noqa: F401
	except Exception:
		missing.append('opencv-python')

	if missing:
		print('Missing packages: ' + ', '.join(missing))
		print('Install them with:')
		print('  python -m pip install ' + ' '.join(missing))
		return False
	return True


def announce_time(engine):
	now = datetime.now().strftime('%H:%M:%S')
	text = f"Current time is {now}"
	engine.say(text)
	engine.runAndWait()

def announce(engine, text: str):
	"""Speak arbitrary text using the TTS engine."""
	try:
		engine.say(text)
		engine.runAndWait()
	except Exception:
		# ignore TTS errors so detection continues
		print('TTS error when speaking:', text)

def main():
	if not ensure_packages():
		return

	from ultralytics import YOLO
	import pyttsx3

	model_path = os.path.join(os.path.dirname(__file__), 'yolov8n.pt')
	if not os.path.exists(model_path):
		print(f'Model not found at {model_path}. Please place yolov8n.pt in the same folder.')
		return

	print('Loading model...')
	model = YOLO(model_path)

	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print('Cannot open webcam')
		return

	os.makedirs('captures', exist_ok=True)

	engine = pyttsx3.init()
	# quieter voice rate
	try:
		rate = engine.getProperty('rate')
		engine.setProperty('rate', max(120, rate - 25))
	except Exception:
		pass

	last_announce = 0
	announce_cooldown = 2.0  # minimum seconds between spoken announcements
	# track whether a car was present in the previous frame
	previous_car = False
	# track previous count so we announce when the number of vehicles changes
	previous_count = 0
	# which class names we consider as vehicles
	vehicle_names = set(['car', 'truck', 'bus', 'motorcycle'])

	print('Starting webcam. Press q to quit.')
	while True:
		ret, frame = cap.read()
		if not ret:
			print('Failed to grab frame')
			break

		# run detection
		try:
			results = model(frame, imgsz=640)
		except Exception as e:
			print('Model inference error:', e)
			break

		# ultralytics returns a list-like of results; take first
		if len(results) == 0:
			detections = []
		else:
			r = results[0]
			boxes = getattr(r, 'boxes', None)
			detections = []
			if boxes is not None:
				# boxes.xyxy, boxes.cls, boxes.conf
				xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, 'xyxy') else []
				cls = boxes.cls.cpu().numpy() if hasattr(boxes, 'cls') else []
				conf = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else []
				for i in range(len(xyxy)):
					detections.append((xyxy[i], int(cls[i]), float(conf[i])))

		# iterate detections and look for vehicle classes (may be multiple per frame)
		vehicle_count = 0
		for (xy, cls_id, conf) in detections:
			# attempt to resolve class name
			name = r.names.get(cls_id, str(cls_id)) if hasattr(r, 'names') else str(cls_id)
			lname = str(name).lower()
			if lname in vehicle_names:
				vehicle_count += 1
				x1, y1, x2, y2 = map(int, xy)
				cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
				label = f"{name} {conf:.2f}"
				cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

				# save crop
				crop = frame[y1:y2, x1:x2]
				if crop.size > 0:
					timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
					fname = os.path.join('captures', f'car_{timestamp}.jpg')
					cv2.imwrite(fname, crop)

		# announce when the number of detected vehicles changes
		now_ts = time.time()
		if vehicle_count != previous_count and (now_ts - last_announce) > announce_cooldown:
			now_str = datetime.now().strftime('%H:%M:%S')
			# announce in Thai: "ตอนนี้มีรถ X คัน เวลา HH:MM:SS"
			text = f"ตอนนี้มีรถ {vehicle_count} คัน เวลา {now_str}"
			announce(engine, text)
			last_announce = now_ts
			previous_count = vehicle_count

		# show frame
		cv2.imshow('Car Detector', frame)
		if cv2.waitKey(1) & 0xFF == ord('q'):
			break

	cap.release()
	cv2.destroyAllWindows()


if __name__ == '__main__':
	main()

