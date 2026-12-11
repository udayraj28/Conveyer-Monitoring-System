# Input videos

Put your MP4 or AVI files here (other containers OpenCV can decode also work). Videos in this folder are committed with the repository.

- Default: `videos/conveyor.mp4` (set by `video_path` in `config.yaml`).
- CLI: `python main.py --video videos/my_clip.mp4`
- Dashboard: the sidebar lists every video in this folder.

Tips for usable footage:
- Fixed camera (no pan/zoom/shake); the belt must show visible texture, seams or markings, otherwise
  belt speed will be reported as `INSUFFICIENT DATA` rather than guessed.
- Check you are allowed to use public videos, and avoid footage where workers are identifiable unless
  you have a lawful basis (UK GDPR / EU GDPR).
- After changing camera angle, re-draw the counting line and belt ROI in `config.yaml`.
