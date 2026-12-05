"""把交付的 docx 导成 PDF 并渲染前几页 PNG，用于目视校对排版。"""
import sys
import win32com.client as win32

src, pdf = sys.argv[1], sys.argv[2]
app = win32.Dispatch("KWps.Application")
app.Visible = False
app.DisplayAlerts = 0
doc = app.Documents.Open(src, ReadOnly=True)
doc.SaveAs2(pdf, FileFormat=17)  # 17 = wdFormatPDF
doc.Close(0)
app.Quit()
print("pdf:", pdf)
