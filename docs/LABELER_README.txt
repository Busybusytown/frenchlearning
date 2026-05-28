FrenchAudioLabeler 使用说明

1. 把下面两个内容放在同一个目录中：
   - FrenchAudioLabeler.exe
   - data 文件夹

2. 双击 FrenchAudioLabeler.exe 启动。

3. 软件会自动扫描 data 目录下的所有 wav 文件，并显示：
   - 当前音频
   - 分段文本（如果存在同名 txt）
   - 整段参考文本（如果存在与文件夹同名 txt）

4. 勾选错误标签后，点击“保存”或“保存并下一条”。

5. 标注结果会自动保存到：
   - annotations.csv
   - annotations.xls

6. 如果你要重新打包 exe，可以双击：
   - build_labeler_exe.bat
