"""把一个 .doc 转成 .docx（用本机 WPS 的 COM 接口），便于后续用 python-docx 读取结构。"""
import sys
import win32com.client as win32

src = sys.argv[1]
dst = sys.argv[2]

app = win32.Dispatch("KWps.Application")
app.Visible = False
app.DisplayAlerts = 0
doc = app.Documents.Open(src, ReadOnly=True)
# 16 = wdFormatXMLDocument (.docx)
doc.SaveAs2(dst, FileFormat=16)
doc.Close(0)
app.Quit()
print("saved:", dst)
