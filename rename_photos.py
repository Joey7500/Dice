#rename all photos in a folder to 1 to 100

import os


def rename_photos(folder_path):
    photos = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    for i, photo in enumerate(photos, start=1):
        old_path = os.path.join(folder_path, photo)
        new_path = os.path.join(folder_path, f"{i}.jpg")
        os.rename(old_path, new_path)
        
rename_photos("photos")