import cv2
import numpy as np
import time
import os
import base64

from datetime import datetime
from threading import Thread, Lock

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles


from ultralytics import YOLO
from sklearn.cluster import DBSCAN
from pymongo import MongoClient


# ================= CONFIG =================


MODEL_PATH = "yolov8n.pt"

VIDEO_SOURCE = "vi5.mp4"
# RTSP example:
#VIDEO_SOURCE = "rtsp://admin:Multi%40421@122.162.237.4:1030/mode=real&idc=11&ids=2"


CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5

IMAGE_SIZE = 640


MIN_PEOPLE = 4

DBSCAN_DISTANCE = 170


SCREENSHOT_FOLDER = "screenshots"


os.makedirs(
    SCREENSHOT_FOLDER,
    exist_ok=True
)
SERVER_URL = "http://localhost:8000"


# ================= GLOBAL VARIABLES =================


latest_frame = None

total_people = 0

crowd_people = 0

crowd_alert = False

fps_value = 0

# these value is used while saving in mongo
last_alert_time = 0
ALERT_INTERVAL = 10



frame_lock = Lock()



# ================= FASTAPI =================


app = FastAPI(
    title="AI Crowd Detection API"
)
app.mount(
    "/screenshots",
    StaticFiles(directory=SCREENSHOT_FOLDER),
    name="screenshots"
)

# ================= MONGODB =================

MONGO_URL = "mongodb://localhost:27017"

client = MongoClient(MONGO_URL)

db = client["crowd_detection"]

alerts_collection = db["alerts"]

config_collection = db["config"]

print("MongoDB Connected Successfully")

print("Database:", db.name)
print("Collection:", alerts_collection.name)


# ================= LOAD MODEL =================


print("Loading YOLO Model...")

model = YOLO(
    MODEL_PATH
)

print("YOLO Loaded Successfully")



# ================= CAMERA =================


cap = cv2.VideoCapture(
    VIDEO_SOURCE
)


if cap.isOpened():

    print("Camera Connected")

else:

    print("Camera Failed")





# ================= DETECTION FUNCTION =================


def detection_loop():

    global latest_frame
    global total_people
    global crowd_people
    global crowd_alert
    global fps_value
    global last_alert_time


    previous_time = time.time()


    while True:


        ret, frame = cap.read()


        if not ret:

            print("Restarting video...")

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            continue



        frame = cv2.resize(
            frame,
            (1920,1080)
        )



        results = model.track(

            frame,

            classes=[0],

            conf=CONF_THRESHOLD,

            iou=IOU_THRESHOLD,

            imgsz=IMAGE_SIZE,

            persist=True,

            tracker="bytetrack.yaml",

            verbose=False

        )



        centers=[]

        boxes=[]



        for result in results:


            if result.boxes is None:

                continue



            for box in result.boxes:


                xyxy = box.xyxy[0].cpu().numpy()


                x1,y1,x2,y2 = map(
                    int,
                    xyxy
                )


                cx = (x1+x2)//2

                cy = y2



                centers.append(
                    [cx,cy]
                )


                boxes.append(
                    (x1,y1,x2,y2)
                )




        crowd_flags=[False]*len(centers)



        if len(centers)>=MIN_PEOPLE:


            points=np.array(
                centers
            )


            clustering = DBSCAN(

                eps=DBSCAN_DISTANCE,

                min_samples=MIN_PEOPLE

            ).fit(points)



            labels=clustering.labels_



            for i,label in enumerate(labels):


                if label!=-1:

                    crowd_flags[i]=True




        total_people=len(centers)


        crowd_people=sum(
            crowd_flags
        )


        crowd_alert = crowd_people >= MIN_PEOPLE





        # DRAW RESULT


        for i,box in enumerate(boxes):


            x1,y1,x2,y2=box



            if crowd_flags[i]:

                color=(0,0,255)

                text="CROWD ALERT"


            else:

                color=(0,255,0)

                text="PERSON"



            cv2.rectangle(

                frame,

                (x1,y1),

                (x2,y2),

                color,

                2

            )


            cv2.putText(

                frame,

                text,

                (x1,y1-10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                color,

                2

            )





        # DASHBOARD


        cv2.putText(

            frame,

            f"People : {total_people}",

            (40,60),

            cv2.FONT_HERSHEY_SIMPLEX,

            1,

            (255,255,255),

            2

        )


        cv2.putText(

            frame,

            f"Crowd : {crowd_people}",

            (40,100),

            cv2.FONT_HERSHEY_SIMPLEX,

            1,

            (0,0,255) if crowd_alert else (0,255,0),

            2

        )




        # FPS


        current=time.time()


        fps_value = int(
            1/(current-previous_time)
        )


        previous_time=current




        #  SAVE ALERT TO MONGODB 
        
        if crowd_alert and (time.time() - last_alert_time) >= ALERT_INTERVAL:
        
            last_alert_time = time.time()
        
            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    85
                ]
            )
        
            if success:
        
                image_base64 = (
                    "data:image/jpeg;base64," +
                    base64.b64encode(
                        buffer.tobytes()
                    ).decode("utf-8")
                )
                print("Crowd alert detected - saving image to MongoDB...")
        
                alerts_collection.insert_one({
        
                    "eventType": "crowd detection",
        
                    "image": image_base64,
        
                    "total_people": total_people,
        
                    "crowd_people": crowd_people,
        
                    "fps": fps_value,

                    
        
                    "isRead": False,
        
                    "createdAt": datetime.utcnow(),
        
                    "updatedAt": datetime.utcnow()
        
                })
        
                print("Crowd alert saved to MongoDB")
        cv2.imshow("AI Crowd Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break




        with frame_lock:


            latest_frame = frame.copy()
# ================= VIDEO STREAM =================



def generate_frames():


    global latest_frame


    while True:


        with frame_lock:


            if latest_frame is None:

                continue


            frame = latest_frame.copy()



        ret,buffer=cv2.imencode(

            ".jpg",

            frame

        )


        frame=buffer.tobytes()



        yield (

            b"--frame\r\n"

            b"Content-Type: image/jpeg\r\n\r\n"

            + frame +

            b"\r\n"

        )



# ================= API ROUTES =================


@app.get("/")
def home():

    return {
        "message": "AI Crowd Detection API Running"
    }



@app.get("/status")
def status():

    return {

        "total_people": total_people,

        "crowd_people": crowd_people,

        "crowd_alert": crowd_alert,

        "fps": fps_value

    }



@app.get("/video")
def video():

    return StreamingResponse(

        generate_frames(),

        media_type="multipart/x-mixed-replace; boundary=frame"

    )


# ================= CONFIG API =================


from pydantic import BaseModel


class CrowdConfig(BaseModel):

    min_people: int

    distance: int



# POST METHOD
# New configuration set karne ke liye

@app.post("/config")
def create_config(config: CrowdConfig):

    config_collection.insert_one({

    "min_people": config.min_people,

    "distance": config.distance,

    "created_at": datetime.now()

    })

    return {

        "message": "Configuration received",

        "min_people": config.min_people,

        "distance": config.distance

    }



# PUT METHOD
# Existing configuration update karne ke liye

@app.put("/config")
def update_config(config: CrowdConfig):

    global MIN_PEOPLE
    global DBSCAN_DISTANCE


    MIN_PEOPLE = config.min_people

    DBSCAN_DISTANCE = config.distance

    config_collection.update_one(
    {},
    {
        "$set": {
            "min_people": config.min_people,
            "distance": config.distance,
            "updated_at": datetime.now()
        }
    },
    upsert=True
    )

    return {

        "message": "Configuration Updated",

        "MIN_PEOPLE": MIN_PEOPLE,

        "DBSCAN_DISTANCE": DBSCAN_DISTANCE

    }


@app.get("/alerts")
def get_alerts():

    data = []

    
    for alert in alerts_collection.find().sort("time", -1):


        alert["_id"] = str(alert["_id"])

        data.append(alert)

    return data


# DELETE METHOD
# Alert screenshots delete karne ke liye

@app.delete("/screenshots")
def delete_screenshots():

    deleted = 0


    for file in os.listdir(SCREENSHOT_FOLDER):

        path = os.path.join(
            SCREENSHOT_FOLDER,
            file
        )

        os.remove(path)

        deleted += 1


    return {

        "message": "Screenshots deleted",

        "count": deleted

    }



# ================= START THREAD =================


@app.on_event("startup")
def startup_event():

    thread = Thread(
        target=detection_loop
    )

    thread.daemon = True

    thread.start()
# ================= START SERVER =================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )


