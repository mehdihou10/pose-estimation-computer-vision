import cv2
import mediapipe as mp
import math


mpPose = mp.solutions.pose
poses = mpPose.Pose()
mpDraw = mp.solutions.drawing_utils

class PoseEstimationClass:

    def __init__(self):

        self.mpPose = mp.solutions.pose
        self.poses = self.mpPose.Pose()
        self.mpDraw = mp.solutions.drawing_utils

    def findPose(self,img):

        imgRGB = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        results = poses.process(imgRGB)

        if results:

           self.poses_landmarks = results.pose_landmarks
        
           if self.poses_landmarks:

                 mpDraw.draw_landmarks(img,self.poses_landmarks,mpPose.POSE_CONNECTIONS)

        return img    
    

    def findPosition(self,img,draw=False):

        lmList = []

        if self.poses_landmarks:

                 h,w,_ = img.shape

                 for id,lm in enumerate(self.poses_landmarks.landmark):
                      cx,cy = int(lm.x * w),int(lm.y * h)
                      lmList.append([id,cx,cy])

        return lmList
    

    def calculate_angle(self,x1, y1, x2, y2, x3, y3):
        
        angle = math.degrees(math.atan2(y1 - y2, x1 - x2) - math.atan2(y3 - y2, x3 - x2))

        if angle < 0:
            angle += 360
        return int(angle)