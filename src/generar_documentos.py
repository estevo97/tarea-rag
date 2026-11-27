from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def crear_docx() -> None:
    documento = Document()
    documento.add_heading("Normas de visita a Fragas do Eume", level=1)

    parrafos = [
        "El acceso a las zonas naturales de Fragas do Eume requiere respeto por el entorno y por las normas de conservación.",
        "Los perros deben mantenerse bajo control y no se permite bañarse fuera de los puntos habilitados.",
        "Las áreas recreativas pueden disponer de mesas y zonas de aparcamiento. Los visitantes deben utilizar los servicios autorizados y retirar sus residuos.",
        "En caso de emergencia, es recomendable informar a los servicios de protección y facilitar la ubicación exacta de la ruta.",
    ]
    for parrafo in parrafos:
        documento.add_paragraph(parrafo)

    documento.save(DOCS / "normas_visita.docx")


def crear_pdf() -> None:
    destino = DOCS / "rutas_recomendadas.pdf"
    pdf = canvas.Canvas(str(destino), pagesize=A4)
    pdf.setTitle("Rutas recomendadas en Fragas do Eume")

    pdf.drawString(72, 800, "Rutas recomendadas en Fragas do Eume")
    texto = pdf.beginText(72, 770)
    texto.setLeading(16)
    for linea in (
        "La ruta al monasterio de Caaveiro tiene tramos estrechos y pendientes.",
        "Se recomienda consultar el estado del sendero antes de comenzar.",
        "La duración aproximada depende del punto de inicio y del ritmo del grupo.",
        "Los niños deben ir acompañados y no conviene realizar la ruta con riesgo de tormenta.",
        "La ruta de los puentes permite observar el río Eume sin alejarse del itinerario señalado.",
    ):
        texto.textLine(linea)
    pdf.drawText(texto)
    pdf.save()


if __name__ == "__main__":
    DOCS.mkdir(parents=True, exist_ok=True)
    crear_docx()
    crear_pdf()
    print(f"Documentos DOCX y PDF creados en {DOCS}")
