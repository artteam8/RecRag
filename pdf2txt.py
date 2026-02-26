import os

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import EasyOcrOptions

pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = True  # Включаем OCR
pipeline_options.do_table_structure = True  # Сохраняем таблицы (вам это нужно)

# Настраиваем OCR на русский и английский
ocr_options = EasyOcrOptions()
ocr_options.lang = ['ru', 'en']  # Вот здесь указываем оба языка!
pipeline_options.ocr_options = ocr_options

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)


dir = os.path.join(os.getcwd(), "rec_russco")
save = os.path.join(os.getcwd(), "md_russco")

for filename in os.listdir(dir):
    if filename.replace(".pdf", ".md") in os.listdir(save):
        continue
    result = converter.convert(os.path.join(dir, filename))
    md = result.document.export_to_markdown()

    #print(result.document.export_to_markdown())
    with open(os.path.join(save, filename.replace(".pdf", ".md")), "w") as file:
        file.write(md)
    print(filename)
