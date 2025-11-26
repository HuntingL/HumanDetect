import cv2
from ultralytics import solutions
import subprocess, glob, csv, gc
import numpy as np
from os.path import splitext
from multiprocessing import Pool
# conda env yolo

# yolo模型路径和视频输入输出路径
MODELPATH = 'yolo_model\\yolo11l.pt'
INPUTPATH = "F:\\Nov\\wkd\\"
OUTPUTPATH = "F:\\Nov\\wkd\\out\\"
# INPUTPATH = "D:\\Street_Vitality\\Nov\\work\\"
# OUTPUTPATH = "D:\\Street_Vitality\\Nov\\work\\out\\"
STREETLIST = ['YH_R', 'NH_R', 'GL_R',
              'JJX_ZX', 'SJX', 'ZX',
              'FF_R'
              ]
# STREETLIST = ['HHJ', 'MTJ', 
#               'PG_S', 'YH_S', 'ZP_R',
#               'FF_R'
#               ]

def get_rotation_angle(video_path):
    """获取视频的旋转角度"""
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream_side_data=rotation',
        '-of', 'csv=p=0', video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        angle = int(result.stdout.strip())
    except ValueError:
        angle = 0
    return angle

def count_objects_in_region(video_path, output_video_path, model_path):
    """处理视频旋转并计数特定类别的物体"""
    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), "Error reading video file"
    
    # 获取原始宽高和旋转角度
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    angle = get_rotation_angle(video_path)
    # angle = -90

    # 根据旋转角度调整输出尺寸
    if angle in [90, 270, -90, -270]:
        output_w, output_h = orig_h, orig_w
    else:
        output_w, output_h = orig_w, orig_h
    
    video_writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (output_w, output_h)  # 确保尺寸正确
    )

    # 根据实际方向设置区域点
    if output_w < output_h:  # 竖屏
        region_points = [(output_w//2-100, 0), (output_w//2+100, 0),
                          (output_w//2+100, output_h), (output_w//2-100, output_h)]
    else:  # 横屏
        region_points = [(260, 0), (260, output_h), (300, output_h), (300, 1),
                         (output_w-300, 1), (output_w-300, output_h), (output_w-260, output_h), (output_w-260, 0)]

    counter = solutions.ObjectCounter(show=False, region=region_points, model=model_path)

    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            break
        
        # 根据旋转角度调整帧方向
        if (angle == 90) or (angle == -270):
            im0 = cv2.rotate(im0, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif (angle == 180) or (angle == -180):
            im0 = cv2.rotate(im0, cv2.ROTATE_180)
        elif (angle == 270) or (angle == -90):
            im0 = cv2.rotate(im0, cv2.ROTATE_90_CLOCKWISE)

        results = counter(im0)
        video_writer.write(results.plot_im)

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

    if "person" in counter.classwise_counts:
        return counter.classwise_counts['person']['IN'] + counter.classwise_counts['person']['OUT']
    else:
        return 0

def traversal_video(path, mark):
    population = 0
    for videoPath in glob.iglob(path + "*.mp4"):
        temp0, temp1 = splitext(videoPath)
        videoName = temp0.split("\\")[-1]
        population += count_objects_in_region(videoPath,
                                              OUTPUTPATH + "out-" + videoName + ".mp4",
                                              MODELPATH)
    return population, mark

def main_traversal_in_directory_order():
    resultList = []
    pool0 = Pool(processes=4)
    processCounter = 0
    outlist = {}
    for streetName in STREETLIST:
        outlist[streetName] = {}
        for hour in range(9, 22, 2):
            # print(INPUTPATH + streetName + '\\' + str(hour) + '\\')
            one_count_task = pool0.apply_async(traversal_video, 
                                               (INPUTPATH + streetName + '\\' + str(hour) + '\\',
                                                (streetName, str(hour))))
            resultList.append(one_count_task)

            if processCounter > 1:
                processCounter = 0
                while (resultList):
                    temp0, temp1 = resultList[0].get()
                    outlist[temp1[0]][temp1[1]] = temp0
                    resultList.pop(0)
                gc.collect()

    pool0.close()
    pool0.join()
    while (resultList):
        temp0, temp1 = resultList[0].get()
        outlist[temp1[0]][temp1[1]] = temp0
        resultList.pop(0)
    del temp0, temp1
    gc.collect()

    # 将结果保存到文件
    print(outlist)
    np.save(OUTPUTPATH + 'populationDict.npy', outlist)
    with open(INPUTPATH + 'populationDict.csv', mode='a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([' '] + STREETLIST)
        for hour in range(9, 22, 2):
            temp0 = [str(hour) + ':00']
            for streetName in STREETLIST:
                temp0.append(outlist[streetName][str(hour)])
            writer.writerow(temp0)

if __name__ == "__main__":
    main_traversal_in_directory_order()
    
