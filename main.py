import streamlit as st
import pdfplumber
import io
import math
import base64
from openai import OpenAI
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CHARS_PER_PAGE      = 3000   # approx chars per PDF page
SMALL_DOC_PAGES     = 20     # docs <= this: 1 direct summarization call
MEDIUM_CHUNK_PAGES  = 40     # docs 20-100p: chunk size
LARGE_CHUNK_PAGES   = 50     # docs >100p: chunk size
MAX_CONTEXT_CHARS   = 200000 # mega-context sent to analysis prompts (~50k tokens)
MODEL               = "gpt-4o"

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & CSS
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Analisador de Concessoes",
    page_icon="🛣️",
    layout="wide",
)

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .header-box {
        background: linear-gradient(135deg, #1a3a5c 0%, #2d6a9f 100%);
        padding: 2rem 2.5rem; border-radius: 12px;
        margin-bottom: 2rem; color: white;
    }
    .header-box h1 { color: white; font-size: 2rem; margin: 0; }
    .header-box p  { color: #c8dff0; margin: 0.4rem 0 0 0; font-size: 1rem; }
    .doc-chip {
        display: inline-block; background: #e8f0fe;
        color: #1a3a5c; border-radius: 20px;
        padding: 2px 12px; margin: 3px; font-size: 0.82rem;
    }
    .doc-chip.large { background: #fff3cd; color: #856404; }
    .step-header { font-size: 1.1rem; font-weight: 700; color: #1a3a5c; margin: 1rem 0 0.3rem 0; }
    .meta-box {
        background: #f0f4f8; border-radius: 8px;
        padding: 0.8rem 1.2rem; margin: 0.5rem 0;
        font-size: 0.88rem; color: #333;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-box">
    <h1>🛣️ Analisador de Concessoes Rodoviarias</h1>
    <p>Pipeline inteligente · Sumarizacao por documento · Relatorio executivo em PDF</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuracao")
    api_key = os.getenv("OPENAI_API_KEY")
    st.markdown("---")
    st.markdown("### Pipeline de Processamento")
    st.markdown("""
**Etapa 1 — Ingestion**
Extrai texto de cada PDF e classifica por tamanho

**Etapa 2 — Sumarizacao**
- Docs menor ou igual 20p: 1 chamada direta
- Docs 20-100p: chunks de 40p
- Docs maior 100p: chunks de 50p

**Etapa 3 — Analise**
8 secoes do relatorio com mega-contexto

**Etapa 4 — PDF**
Exportacao do relatorio completo
    """)
    st.markdown("---")
    st.markdown("### Secoes do Relatorio")
    for s in ["1. Sumario Executivo","2. Analise do Ativo","3. Demanda e Trafego",
              "4. Analise Financeira","5. Analise Regulatoria",
              "6. Matriz de Particularidades","7. Matriz de Riscos","8. Recomendacao Final"]:
        st.markdown(f"**{s}**")

# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_BASE = """Voce e um analista senior de M&A especializado em concessoes de infraestrutura 
rodoviaria no Brasil, com amplo conhecimento em leiloes da ANTT e ARTESP. 
Seu estilo e direto, objetivo e voltado para tomada de decisao executiva. 
Responda sempre em portugues. Seja conciso e assertivo."""

SUMMARIZE_CHUNK_PROMPT = """Voce esta pre-processando um trecho de documento de concessao rodoviaria.
Extraia e estruture APENAS as informacoes relevantes para analise de investimento, cobrindo:
- Malha viaria (extensao, tipo de pista, localizacao, obras de arte)
- Trafego e demanda (VMD, crescimento, composicao)
- Aspectos financeiros (Capex, Opex, tarifas, TIR/VPL)
- Aspectos regulatorios e contratuais (prazo, obrigacoes, metas, penalidades)
- Riscos identificados
- Qualquer dado ou clausula fora do padrao do setor

Ignore preambulos legais, formatacoes, repeticoes e conteudo irrelevante para investimento.
Seja objetivo. Maximo 600 palavras."""

CONSOLIDATE_PROMPT = """Voce recebeu multiplos resumos de diferentes trechos do mesmo documento.
Consolide-os em um unico resumo coerente, eliminando repeticoes e mantendo todas as informacoes relevantes.
Organize por tema: ativo fisico, demanda, financeiro, regulatorio, riscos.
Maximo 800 palavras."""

ANALYSIS_SECTIONS = [
    {
        "id": "sumario",
        "title": "1. Sumario Executivo",
        "prompt": """Com base nos documentos fornecidos, redija um Sumario Executivo conciso (maximo 3 paragrafos) contendo:
1. Descricao resumida do ativo (malha, localizacao, prazo da concessao)
2. Principais oportunidades identificadas
3. Recomendacao preliminar de investimento: FAVORAVEL, NEUTRO ou DESFAVORAVEL com justificativa de 1 linha.
Seja direto. Nao repita informacoes obvias do edital."""
    },
    {
        "id": "ativo",
        "title": "2. Analise do Ativo",
        "prompt": """Com base nos documentos fornecidos, analise o ativo fisico da concessao:
- Extensao total da malha e tipo de pista (simples/dupla)
- Quantidade e estado das obras de arte especiais (pontes, viadutos, tuneis)
- Historico de conservacao e nivel de degradacao atual
- Localizacao estrategica e conectividade com outros corredores
Apresente em topicos objetivos. Destaque qualquer caracteristica fora do padrao do setor."""
    },
    {
        "id": "demanda",
        "title": "3. Analise de Demanda e Trafego",
        "prompt": """Com base nos documentos fornecidos, analise a demanda e o trafego:
- Volume Medio Diario (VMD) atual e historico disponivel
- Taxa de crescimento historica e projecoes oficiais
- Composicao do trafego (veiculos leves vs. pesados)
- Sazonalidade e picos identificados
- Sensibilidade da demanda a fatores economicos regionais
Seja quantitativo sempre que os dados permitirem."""
    },
    {
        "id": "financeiro",
        "title": "4. Analise Financeira",
        "prompt": """Com base nos documentos fornecidos, elabore uma analise financeira:
- Capex total previsto (obrigatorio e discricionario) e cronograma
- Estimativa de Opex anual
- Receita tarifaria projetada (tarifa base + reajustes previstos)
- Indicadores de retorno (TIR, VPL, payback) ou estimativa qualitativa se nao disponivel
- Principais premissas financeiras do edital
Destaque qualquer premissa que pareca agressiva ou conservadora demais."""
    },
    {
        "id": "regulatorio",
        "title": "5. Analise Regulatoria e Contratual",
        "prompt": """Com base nos documentos fornecidos, analise os aspectos regulatorios e contratuais:
- Prazo total da concessao e possibilidade de prorrogacao
- Obrigacoes de obra por fase/periodo
- Metas de desempenho operacional (IRI, IGG ou equivalentes)
- Regime de penalidades e multas
- Mecanismos de reequilibrio economico-financeiro
Sinalize clausulas que representem risco contratual relevante."""
    },
    {
        "id": "particularidades",
        "title": "6. Matriz de Particularidades",
        "prompt": """Com base nos documentos fornecidos, identifique o que torna ESTE leilao unico em relacao ao benchmark do setor:

DIFERENCIAIS POSITIVOS (ex: malha consolidada, trafego resiliente, tarifa competitiva):
- Liste ate 5 itens especificos

DIFERENCIAIS NEGATIVOS (ex: Capex elevado, obras de arte criticas, regiao de baixo crescimento):
- Liste ate 5 itens especificos

Seja especifico, evite generalizacoes."""
    },
    {
        "id": "riscos",
        "title": "7. Matriz de Riscos",
        "prompt": """Com base nos documentos fornecidos, monte uma matriz de riscos. Para cada risco informe:
- Categoria (Tecnico / Financeiro / Regulatorio / Politico / Ambiental)
- Descricao objetiva
- Probabilidade: Alta / Media / Baixa
- Impacto: Alto / Medio / Baixo

Liste no maximo 8 riscos, ordenados do mais critico ao menos critico."""
    },
    {
        "id": "recomendacao",
        "title": "8. Recomendacao Final",
        "prompt": """Com base em todas as analises anteriores abaixo, redija a Recomendacao Final:

{resumo}

Deve conter:
1. Veredicto final: FAVORAVEL / NEUTRO / DESFAVORAVEL
2. Tres principais razoes que sustentam o veredicto
3. Dois pontos criticos para aprofundar na due diligence

Maximo 1 pagina. Tom executivo e assertivo."""
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def download_link(label, data, filename, mime, primary=False):
    if isinstance(data, str):
        b64 = base64.b64encode(data.encode("utf-8")).decode()
    elif hasattr(data, "getvalue"):
        b64 = base64.b64encode(data.getvalue()).decode()
    else:
        b64 = base64.b64encode(data).decode()
    bg = "#ff4b4b" if primary else "#f0f2f6"
    fg = "white" if primary else "#31333F"
    border = "#ff4b4b" if primary else "rgba(49,51,63,0.2)"
    return (
        f'<a href="data:{mime};base64,{b64}" download="{filename}" '
        f'style="display:block;text-align:center;padding:0.45rem 1rem;'
        f'border-radius:0.25rem;text-decoration:none;font-weight:400;'
        f'width:100%;box-sizing:border-box;background:{bg};color:{fg};'
        f'border:1px solid {border};margin:0.25rem 0;font-size:0.9rem;">'
        f'{label}</a>'
    )


def extract_text_from_pdf(file_bytes):
    pages = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                pages.append(t)
    except Exception as e:
        pages.append(f"[Erro ao extrair: {e}]")
    return pages


def chunk_pages(pages, chunk_size):
    chunks = []
    for i in range(0, len(pages), chunk_size):
        chunks.append("\n".join(pages[i:i+chunk_size]))
    return chunks


def call_api(client, system, user_content):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.3,
        max_tokens=1200,
    )
    return response.choices[0].message.content


def summarize_document(client, doc_name, pages, log_fn):
    n_pages = len(pages)
    calls_used = 0

    if n_pages <= SMALL_DOC_PAGES:
        full_text = "\n".join(pages)[:60000]
        log_fn(f"  Sumarizando diretamente ({n_pages}p)...")
        summary = call_api(
            client, SYSTEM_BASE,
            f"DOCUMENTO: {doc_name}\n\n{SUMMARIZE_CHUNK_PROMPT}\n\nCONTEUDO:\n{full_text}"
        )
        calls_used = 1
    else:
        chunk_size = LARGE_CHUNK_PAGES if n_pages > 100 else MEDIUM_CHUNK_PAGES
        chunks = chunk_pages(pages, chunk_size)
        log_fn(f"  {n_pages}p dividido em {len(chunks)} chunks de {chunk_size}p...")

        chunk_summaries = []
        for idx, chunk_text in enumerate(chunks):
            log_fn(f"     Chunk {idx+1}/{len(chunks)}...")
            s = call_api(
                client, SYSTEM_BASE,
                f"DOCUMENTO: {doc_name} — Trecho {idx+1}/{len(chunks)}\n\n"
                f"{SUMMARIZE_CHUNK_PROMPT}\n\nCONTEUDO:\n{chunk_text[:60000]}"
            )
            chunk_summaries.append(s)
            calls_used += 1

        log_fn(f"  Consolidando {len(chunks)} resumos...")
        combined = "\n\n---\n\n".join(
            [f"TRECHO {i+1}:\n{s}" for i, s in enumerate(chunk_summaries)]
        )
        summary = call_api(
            client, SYSTEM_BASE,
            f"DOCUMENTO: {doc_name}\n\n{CONSOLIDATE_PROMPT}\n\nRESUMOS DOS TRECHOS:\n{combined}"
        )
        calls_used += 1

    return summary, calls_used


def build_mega_context(doc_summaries):
    sections = []
    for name, summary in doc_summaries.items():
        sections.append(
            f"{'='*60}\n"
            f"DOCUMENTO: {name}\n"
            f"{'='*60}\n"
            f"{summary}\n"
        )
    full = "\n\n".join(sections)
    if len(full) > MAX_CONTEXT_CHARS:
        full = full[:MAX_CONTEXT_CHARS] + "\n\n[... contexto truncado por limite de tokens ...]"
    return full


def generate_pdf_report(sections_results, concessao_name, doc_summaries, total_calls):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2*cm,
    )
    styles = getSampleStyleSheet()

    title_s = ParagraphStyle('T', parent=styles['Title'],
        fontSize=20, textColor=HexColor('#1a3a5c'),
        spaceAfter=6, fontName='Helvetica-Bold')
    sub_s = ParagraphStyle('S', parent=styles['Normal'],
        fontSize=10, textColor=HexColor('#2d6a9f'), spaceAfter=4)
    head_s = ParagraphStyle('H', parent=styles['Heading1'],
        fontSize=13, textColor=HexColor('#1a3a5c'),
        spaceBefore=18, spaceAfter=8, fontName='Helvetica-Bold')
    body_s = ParagraphStyle('B', parent=styles['Normal'],
        fontSize=10, textColor=HexColor('#333333'),
        leading=16, spaceAfter=6)
    meta_s = ParagraphStyle('M', parent=styles['Normal'],
        fontSize=8, textColor=HexColor('#666666'),
        leading=12, spaceAfter=4)
    foot_s = ParagraphStyle('F', parent=styles['Normal'],
        fontSize=8, textColor=HexColor('#888888'), alignment=1)

    def hr(thick=2):
        return HRFlowable(width="100%", thickness=thick,
                          color=HexColor('#2d6a9f'), spaceAfter=14)

    story = []

    # Cover
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("Relatorio de Analise de Concessao Rodoviaria", title_s))
    story.append(Paragraph(f"Ativo: {concessao_name}", sub_s))
    story.append(Paragraph(f"Gerado em: {datetime.now().strftime('%d/%m/%Y as %H:%M')}", sub_s))
    story.append(Paragraph(f"Documentos analisados: {len(doc_summaries)}  |  Chamadas de API: {total_calls}", meta_s))
    story.append(hr(2))
    story.append(Paragraph(
        "Este relatorio foi gerado automaticamente com base nos documentos fornecidos. "
        "As analises sao de carater indicativo e devem ser complementadas por due diligence detalhada.",
        body_s
    ))
    story.append(Spacer(1, 0.5*cm))

    # Document index
    story.append(Paragraph("Documentos Processados", head_s))
    story.append(hr(0.5))
    for i, name in enumerate(doc_summaries.keys(), 1):
        story.append(Paragraph(f"{i}. {name}", meta_s))
    story.append(PageBreak())

    # Analysis sections
    for sec in sections_results:
        story.append(Paragraph(sec['title'], head_s))
        story.append(hr(0.5))
        for line in sec['content'].split('\n'):
            line = line.strip()
            if line:
                line = line.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
                story.append(Paragraph(line, body_s))
        story.append(Spacer(1, 0.4*cm))

    story.append(hr(0.5))
    story.append(Paragraph(
        "Relatorio gerado por Analisador de Concessoes Rodoviarias  |  Confidencial  |  Uso interno",
        foot_s
    ))

    doc.build(story)
    buf.seek(0)
    return buf


# ─────────────────────────────────────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.markdown("### Documentos")
    uploaded_files = st.file_uploader(
        "Carregue todos os documentos da concessao (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Edital, PER, estudos de trafego, relatorios de conservacao, planilhas financeiras, etc."
    )
    concessao_name = st.text_input(
        "Nome do ativo / concessao",
        placeholder="Ex: Rodovia BR-050 — Lote 3 MG/GO",
    )

with col2:
    st.markdown("### Diagnostico dos Documentos")
    if uploaded_files:
        total_files = len(uploaded_files)
        small_docs, large_docs = [], []
        estimated_calls = 8  # analysis sections

        for f in uploaded_files:
            raw = f.read()
            f.seek(0)
            est_pages = max(1, len(raw) // 50000)
            if est_pages > SMALL_DOC_PAGES:
                large_docs.append((f.name, est_pages))
                chunk_size = LARGE_CHUNK_PAGES if est_pages > 100 else MEDIUM_CHUNK_PAGES
                n_chunks = math.ceil(est_pages / chunk_size)
                estimated_calls += n_chunks + 1
            else:
                small_docs.append((f.name, est_pages))
                estimated_calls += 1

        st.markdown(f"**{total_files} documentos** · ~{estimated_calls} chamadas estimadas")

        if large_docs:
            st.markdown("**Documentos grandes** (serao divididos em chunks):")
            for name, pages in large_docs:
                st.markdown(f'<span class="doc-chip large">📄 {name[:40]} (~{pages}p)</span>',
                            unsafe_allow_html=True)
        if small_docs:
            st.markdown("**Documentos pequenos** (sumarizacao direta):")
            chips = "".join([f'<span class="doc-chip">📄 {n[:35]}</span>' for n, _ in small_docs])
            st.markdown(chips, unsafe_allow_html=True)

        if estimated_calls > 80:
            st.warning(f"Estimativa de {estimated_calls} chamadas acima do limite de 80.")
    else:
        st.info("Faca o upload dos documentos para ver o diagnostico.")

st.markdown("---")
ready = bool(api_key and uploaded_files and concessao_name)
if not ready:
    missing = []
    if not api_key: missing.append("API Key")
    if not uploaded_files: missing.append("documentos")
    if not concessao_name: missing.append("nome do ativo")
    st.warning(f"Para iniciar, preencha: {', '.join(missing)}")

if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
    st.session_state.doc_summaries = {}
    st.session_state.sections_results = []
    st.session_state.mega_context = ""
    st.session_state.total_calls = 0
    st.session_state.concessao_name = ""

run_btn = st.button("Iniciar Analise Completa", disabled=not ready,
                    type="primary", use_container_width=True)


def reset_analysis():
    st.session_state.analysis_complete = False
    st.session_state.doc_summaries = {}
    st.session_state.sections_results = []
    st.session_state.mega_context = ""
    st.session_state.total_calls = 0
    st.session_state.concessao_name = ""
    st.session_state.pop("pdf_bytes", None)


def display_saved_results(sections_results, mega_context, doc_summaries, total_calls, concessao_name):
    st.success(f"Etapa 1+2 concluida — {len(doc_summaries)} documentos processados em {total_calls} chamadas")

    st.markdown(
        download_link("⬇ Baixar Mega-Contexto", mega_context, "mega_contexto.txt", "text/plain"),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="step-header">Etapa 4 — Exportacao do Relatorio</div>',
                unsafe_allow_html=True)

    if "pdf_bytes" in st.session_state and st.session_state.pdf_bytes:
        pdf_bytes = st.session_state.pdf_bytes
    else:
        with st.spinner("Gerando PDF..."):
            pdf_buf = generate_pdf_report(sections_results, concessao_name, doc_summaries, total_calls)
            pdf_bytes = pdf_buf.getvalue()
            st.session_state.pdf_bytes = pdf_bytes

    filename = (f"relatorio_{concessao_name.replace(' ','_')[:30]}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M')}.pdf")

    st.markdown(
        download_link("⬇ Baixar Relatorio Completo em PDF", pdf_bytes, filename, "application/pdf", primary=True),
        unsafe_allow_html=True,
    )

    st.button(
        "Reiniciar Processo",
        on_click=reset_analysis,
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("### Preview do Relatorio")
    ca, cb, cc, cd = st.columns(4)
    ca.metric("Documentos", len(doc_summaries))
    cb.metric("Chamadas API", total_calls)
    cc.metric("Secoes geradas", len(sections_results))
    cd.metric("Contexto", f"{len(mega_context)//1000}k chars")

    for sec in sections_results:
        with st.expander(f"📄 {sec['title']}", expanded=False):
            st.markdown(sec['content'])


if st.session_state.analysis_complete and not run_btn:
    display_saved_results(
        st.session_state.sections_results,
        st.session_state.mega_context,
        st.session_state.doc_summaries,
        st.session_state.total_calls,
        st.session_state.concessao_name,
    )

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    client = OpenAI(api_key=api_key)
    total_calls = 0
    doc_summaries = {}

    st.markdown("---")

    # ── ETAPA 1+2 ─────────────────────────────────────────────────────────
    st.markdown('<div class="step-header">Etapa 1+2 — Ingestion e Sumarizacao dos Documentos</div>',
                unsafe_allow_html=True)

    n_docs = len(uploaded_files)
    ingestion_progress = st.progress(0)
    ingestion_log = st.empty()
    log_lines = []

    def log(msg):
        log_lines.append(msg)
        ingestion_log.markdown(
            '<div class="meta-box">' + "<br>".join(log_lines[-14:]) + '</div>',
            unsafe_allow_html=True
        )

    for doc_idx, f in enumerate(uploaded_files):
        log(f"[{doc_idx+1}/{n_docs}] {f.name}")
        raw = f.read()
        f.seek(0)

        pages = extract_text_from_pdf(raw)
        n_pages = len(pages)
        log(f"  {n_pages} paginas extraidas")

        summary, calls = summarize_document(client, f.name, pages, log)
        doc_summaries[f.name] = summary
        total_calls += calls

        log(f"  Resumido em {calls} chamada(s) | Total ate agora: {total_calls}")
        ingestion_progress.progress((doc_idx + 1) / n_docs)

    mega_context = build_mega_context(doc_summaries)
    log(f"Mega-contexto montado: {len(mega_context):,} caracteres")

    st.success(f"Etapa 1+2 concluida — {n_docs} documentos processados em {total_calls} chamadas")

    st.markdown(
        download_link("⬇ Baixar Mega-Contexto", mega_context, "mega_contexto.txt", "text/plain"),
        unsafe_allow_html=True,
    )

    # ── ETAPA 3 ───────────────────────────────────────────────────────────
    st.markdown('<div class="step-header">Etapa 3 — Analise por Secao do Relatorio</div>',
                unsafe_allow_html=True)

    analysis_progress = st.progress(0)
    sections_results = []
    section_status = st.empty()

    for i, section in enumerate(ANALYSIS_SECTIONS):
        section_status.markdown(f"Gerando **{section['title']}**...")

        prompt = section["prompt"]
        if section["id"] == "recomendacao":
            resumo = "\n\n".join([f"### {s['title']}\n{s['content']}" for s in sections_results])
            prompt = prompt.replace("{resumo}", resumo)
            user_content = (f"CONTEXTO DOS DOCUMENTOS:\n\n{mega_context[:80000]}"
                            f"\n\n---\n\n{prompt}")
        else:
            user_content = f"CONTEXTO DOS DOCUMENTOS:\n\n{mega_context}\n\n---\n\n{prompt}"

        try:
            content = call_api(client, SYSTEM_BASE, user_content)
            total_calls += 1
        except Exception as e:
            content = f"Erro ao gerar esta secao: {e}"

        sections_results.append({"title": section["title"], "content": content})
        analysis_progress.progress((i + 1) / len(ANALYSIS_SECTIONS))
        section_status.markdown(f"Concluido: **{section['title']}**")

    st.success(f"Etapa 3 concluida — 8 secoes geradas | Total de chamadas: {total_calls}")

    # ── ETAPA 4 ───────────────────────────────────────────────────────────
    st.markdown('<div class="step-header">Etapa 4 — Exportacao do Relatorio</div>',
                unsafe_allow_html=True)

    with st.spinner("Gerando PDF..."):
        pdf_buf = generate_pdf_report(sections_results, concessao_name, doc_summaries, total_calls)
        st.session_state.pdf_bytes = pdf_buf.getvalue()

    # SAVE ALL STATE HERE - BEFORE ANY DOWNLOADS
    st.session_state.doc_summaries = doc_summaries
    st.session_state.sections_results = sections_results
    st.session_state.mega_context = mega_context
    st.session_state.total_calls = total_calls
    st.session_state.concessao_name = concessao_name
    st.session_state.analysis_complete = True

    filename = (f"relatorio_{concessao_name.replace(' ','_')[:30]}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M')}.pdf")

    st.markdown(
        download_link("⬇ Baixar Relatorio Completo em PDF", st.session_state.pdf_bytes, filename, "application/pdf", primary=True),
        unsafe_allow_html=True,
    )

    st.button(
        "Reiniciar Processo",
        on_click=reset_analysis,
        use_container_width=True,
    )

    # ── Metrics + preview ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Preview do Relatorio")
    ca, cb, cc, cd = st.columns(4)
    ca.metric("Documentos", len(doc_summaries))
    cb.metric("Chamadas API", total_calls)
    cc.metric("Secoes geradas", len(sections_results))
    cd.metric("Contexto", f"{len(mega_context)//1000}k chars")

    for sec in sections_results:
        with st.expander(f"📄 {sec['title']}", expanded=False):
            st.markdown(sec['content'])