(function () {
  'use strict';

  const byId = (id) => document.getElementById(id);
  const layout = byId('workspace-panels');
  const panel = byId('report-preview');
  const title = byId('preview-title');
  const divider = byId('preview-divider');
  const stacked = window.matchMedia('(max-width: 58rem)');
  const minSize = Number(divider.getAttribute('aria-valuemin'));
  const maxSize = Number(divider.getAttribute('aria-valuemax'));
  const close = byId('preview-close');
  const pdf = byId('preview-pdf');
  const workbook = byId('preview-workbook');
  const sheet = byId('preview-sheet');
  const zoom = byId('preview-zoom');
  const zoomOut = byId('preview-zoom-out');
  const zoomIn = byId('preview-zoom-in');
  const table = byId('preview-table');
  const previous = byId('preview-prev');
  const next = byId('preview-next');
  const rows = byId('preview-rows');
  const status = byId('preview-status');
  let workbookUrl = null;
  let page = null;
  let loading = null;
  let opener = null;
  let percent = 100;
  let previewSize = Number(divider.getAttribute('aria-valuenow'));
  let drag = null;

  function setPreviewSize(value) {
    previewSize = Math.max(minSize, Math.min(maxSize, value));
    layout.style.setProperty('--preview-size', `${previewSize}%`);
    divider.setAttribute('aria-valuenow', Math.round(previewSize));
  }

  function stopResize() {
    if (!drag) return;
    const { pointerId } = drag;
    drag = null;
    layout.classList.remove('is-resizing-preview');
    if (divider.hasPointerCapture(pointerId)) divider.releasePointerCapture(pointerId);
  }

  function updateDividerOrientation() {
    stopResize();
    divider.setAttribute('aria-orientation', stacked.matches ? 'horizontal' : 'vertical');
  }

  divider.addEventListener('pointerdown', (event) => {
    if (drag || event.button !== 0) return;
    const { width, height } = layout.getBoundingClientRect();
    drag = {
      pointerId: event.pointerId,
      start: stacked.matches ? event.clientY : event.clientX,
      extent: stacked.matches ? height : width,
      size: previewSize,
    };
    divider.setPointerCapture(event.pointerId);
    layout.classList.add('is-resizing-preview');
  });
  divider.addEventListener('pointermove', (event) => {
    if (drag?.pointerId !== event.pointerId) return;
    const position = stacked.matches ? event.clientY : event.clientX;
    setPreviewSize(drag.size + (drag.start - position) * 100 / drag.extent);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    divider.addEventListener(type, (event) => { if (drag?.pointerId === event.pointerId) stopResize(); });
  }
  divider.addEventListener('keydown', (event) => {
    const grow = stacked.matches ? 'ArrowUp' : 'ArrowLeft';
    const shrink = stacked.matches ? 'ArrowDown' : 'ArrowRight';
    if (event.key === grow) setPreviewSize(previewSize + 2);
    else if (event.key === shrink) setPreviewSize(previewSize - 2);
    else if (event.key === 'Home') setPreviewSize(minSize);
    else if (event.key === 'End') setPreviewSize(maxSize);
    else return;
    event.preventDefault();
  });
  stacked.addEventListener('change', updateDividerOrientation);
  updateDividerOrientation();

  function setZoom(value) {
    percent = value;
    table.style.zoom = percent / 100;
    zoom.textContent = `${percent}%`;
    zoomOut.disabled = percent <= 60;
    zoomIn.disabled = percent >= 160;
  }

  function buildRow(values, styles, heading) {
    const row = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement(heading ? 'th' : 'td');
      if (heading) cell.scope = 'col';
      // Keep document-derived cell values as plain text in the browser preview.
      cell.textContent = value?.text ?? value ?? '';
      row.append(cell);
      const style = styles[value?.style];
      if (!style) continue;
      if (style.fill) {
        cell.style.backgroundColor = style.fill;
        cell.classList.add('filled-cell');
      }
      if (style.color) cell.style.color = style.color;
      if (style.font) cell.style.fontFamily = `${CSS.escape(style.font)}, Arial, sans-serif`;
      if (style.fontSize) cell.style.fontSize = `${style.fontSize}pt`;
      cell.style.fontWeight = style.bold ? 'bold' : 'normal';
      if (style.italic) cell.style.fontStyle = 'italic';
      if (style.vertical) cell.style.verticalAlign = style.vertical === 'center' ? 'middle' : style.vertical;
      cell.style.textAlign = style.horizontal || (value.numeric ? 'right' : 'left');
      cell.classList.toggle('wrap-cell', style.wrap);
    }
    return row;
  }

  function renderSheet(data) {
    const formatted = Array.isArray(data.columns) && Boolean(data.styles);
    const widths = formatted ? data.columns : data.header.map(() => 144);
    const columns = document.createElement('colgroup');
    for (const width of widths) {
      const column = document.createElement('col');
      column.style.width = `${width}px`;
      columns.append(column);
    }
    table.style.width = `${widths.reduce((sum, width) => sum + width, 0)}px`;
    table.classList.toggle('unformatted-sheet', !formatted);
    table.classList.toggle('frozen-header', data.frozenHeader ?? true);
    table.classList.toggle('sheet-gridlines', data.gridlines ?? true);
    const styles = data.styles ?? {};
    const header = document.createElement('thead');
    header.append(buildRow(data.header, styles, true));
    const body = document.createElement('tbody');
    body.append(...data.rows.map((row) => buildRow(row, styles, false)));
    table.replaceChildren(columns, header, body);
    return formatted;
  }

  async function loadSheet(number, offset = 0) {
    loading?.abort();
    const request = new AbortController();
    loading = request;
    const url = new URL(workbookUrl);
    url.searchParams.set('sheet', number);
    url.searchParams.set('offset', offset);
    previous.disabled = next.disabled = true;
    status.textContent = 'Loading sheet…';
    try {
      const response = await fetch(url, { signal: request.signal });
      const data = await response.json();
      if (request.signal.aborted) return;
      if (!response.ok) {
        status.textContent = data.error || 'The sheet could not be opened.';
        return;
      }
      const sheetChanged = page?.sheet !== data.sheet;
      page = data;
      sheet.replaceChildren(...data.sheets.map((name, index) => new Option(name, index)));
      sheet.value = data.sheet;
      const formatted = renderSheet(data);
      table.parentElement.scrollTop = 0;
      if (sheetChanged) table.parentElement.scrollLeft = 0;
      rows.textContent = data.total ? `${data.offset + 1}–${data.offset + data.rows.length} of ${data.total}` : 'No data rows';
      previous.disabled = data.offset === 0;
      next.disabled = data.offset + data.rows.length >= data.total;
      status.textContent = formatted ? '' : 'The sheet is open. Restart the server and refresh to load the workbook colours.';
    } catch {
      if (!request.signal.aborted) status.textContent = 'The sheet could not be opened. Try opening the report again.';
    }
  }

  function dismiss(returnFocus = false) {
    stopResize();
    loading?.abort();
    workbookUrl = null;
    page = null;
    pdf.removeAttribute('src');
    divider.hidden = true;
    panel.hidden = true;
    layout.classList.remove('has-preview');
    if (returnFocus && opener?.isConnected) opener.focus({ preventScroll: true });
  }

  byId('report-links').addEventListener('click', (event) => {
    const button = event.target.closest('[data-preview]');
    if (!button) return;
    const url = new URL(button.dataset.reportUrl, window.location.href);
    url.searchParams.set('preview', '1');
    const isPdf = button.dataset.preview === 'pdf';
    loading?.abort();
    opener = button;
    divider.hidden = false;
    panel.hidden = false;
    layout.classList.add('has-preview');
    title.textContent = isPdf ? 'PDF report' : 'Excel report';
    pdf.hidden = !isPdf;
    workbook.hidden = isPdf;
    if (isPdf) {
      workbookUrl = null;
      url.hash = 'zoom=page-width';
      pdf.src = url.href;
    } else {
      pdf.removeAttribute('src');
      workbookUrl = url;
      page = null;
      sheet.replaceChildren();
      table.replaceChildren();
      rows.textContent = '';
      setZoom(100);
      loadSheet(0);
    }
    close.focus({ preventScroll: true });
  });

  close.addEventListener('click', () => dismiss(true));
  document.addEventListener('report-context-change', () => { if (!panel.hidden) dismiss(); });
  sheet.addEventListener('change', () => loadSheet(sheet.value));
  previous.addEventListener('click', () => { if (page) loadSheet(page.sheet, Math.max(0, page.offset - page.pageSize)); });
  next.addEventListener('click', () => { if (page) loadSheet(page.sheet, page.offset + page.pageSize); });
  zoomOut.addEventListener('click', () => setZoom(percent - 10));
  zoomIn.addEventListener('click', () => setZoom(percent + 10));
}());
