import cv2
from poseEstimationM import PoseEstimationClass
import numpy as np
import time


cap = cv2.VideoCapture("videos/4.mp4")

cv2.namedWindow("Image",cv2.WINDOW_NORMAL)
cv2.resizeWindow("Image",700,480)


detector = PoseEstimationClass()

#Constants
reps = 0
val = 1
min_angle,max_angle = 90,170
min_rec,max_rec = 1800,800

cTime,pTime = 0,0

while True:

    success,img = cap.read()

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img,f"{int(fps)} fps",(200,200),cv2.FONT_HERSHEY_PLAIN,15,(255,0,255),10)

    img = detector.findPose(img)
    lmList = detector.findPosition(img)

    cv2.rectangle(img,((500,800)),(700,1800),(0,255,0),10)

    if len(lmList) != 0:

        _,x1,y1 = lmList[11]
        _,x2,y2 = lmList[13]
        _,x3,y3 = lmList[15]

        cv2.circle(img,(x1,y1),3,(255,0,0),100,cv2.FILLED)
        cv2.circle(img,(x2,y2),3,(255,0,0),100,cv2.FILLED)
        cv2.circle(img,(x3,y3),3,(255,0,0),100,cv2.FILLED)

        cv2.line(img,(x1,y1),(x2,y2),(0,0,255),10)
        cv2.line(img,(x2,y2),(x3,y3),(0,0,255),10)

        angle = detector.calculate_angle(x1,y1,x2,y2,x3,y3)

        if angle > max_angle:
            
            if val == 1:
                reps += 0.5
                val = 0

        elif angle < min_angle:

            if val == 0:
                reps += 0.5
                val = 1
                 
        

        cv2.putText(img,str(angle),(1000,1100),cv2.FONT_HERSHEY_COMPLEX,8,(0,255,0),10)
        cv2.putText(img,"Reps:",(2500,800),cv2.FONT_HERSHEY_COMPLEX,8,(0,255,0),10)
        cv2.putText(img,str(int(reps)),(2500,1100),cv2.FONT_HERSHEY_COMPLEX,8,(0,255,0),10)

        rec_angle = np.interp(angle,[min_angle,max_angle],[min_rec,max_rec])

        cv2.rectangle(img,((500,int(rec_angle))),(700,1800),(0,255,0),cv2.FILLED)


    cv2.imshow('Image',img)
    cv2.waitKey(1)