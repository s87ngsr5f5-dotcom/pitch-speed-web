## 改动摘要

- 解决的问题 / 新增的功能：

## 必检护栏（参考 `PROJECT_HANDBOOK.md`）

- [ ] 本地已通过 `npm run preflight`（0 错误、0 警告）
- [ ] 本地已通过 `python -m unittest discover -s desktop-studio/tests -v`
- [ ] 确认未误替换或量化 `public/models/ball_yolo11n.onnx`（除非已通过 `rebas-r1..r5` 5/5、MAE ≤ 4.0 km/h、0 误报门禁）
- [ ] 若改动前端 UI/JS，已递增 `public/sw.js` 的 `APP_CACHE` 版本号
- [ ] 确认未提交任何 `pitch-private/` 私有影片或 `desktop-studio/output/` 临时产物
