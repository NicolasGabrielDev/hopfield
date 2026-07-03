const drawCanvas = document.querySelector("#drawCanvas");
const originalPreview = document.querySelector("#originalPreview");
const binaryPreview = document.querySelector("#binaryPreview");
const recoveredPreview = document.querySelector("#recoveredPreview");
const symbolResult = document.querySelector("#symbolResult");
const statusMessage = document.querySelector("#statusMessage");
const clearButton = document.querySelector("#clearButton");
const recoverButton = document.querySelector("#recoverButton");
const noiseRange = document.querySelector("#noiseRange");
const noiseValue = document.querySelector("#noiseValue");
const brushRange = document.querySelector("#brushRange");
const brushValue = document.querySelector("#brushValue");
const sampleDigitSelect = document.querySelector("#sampleDigitSelect");
const sampleGrid = document.querySelector("#sampleGrid");
const infoCards = document.querySelector("#infoCards");

const drawContext = drawCanvas.getContext("2d");
const gridCanvas = document.createElement("canvas");
gridCanvas.width = 28;
gridCanvas.height = 28;
const gridContext = gridCanvas.getContext("2d");
let isDrawing = false;
let hasDrawing = false;

function resetCanvas() {
  gridContext.fillStyle = "#ffffff";
  gridContext.fillRect(0, 0, 28, 28);
  renderGrid();
  symbolResult.textContent = "-";
  statusMessage.textContent = "Desenhe um dígito treinado: 0, 3, 5, 7 ou 9.";
  hasDrawing = false;
  clearPreview(originalPreview);
  clearPreview(binaryPreview);
  clearPreview(recoveredPreview);
}

function clearPreview(canvas) {
  const context = canvas.getContext("2d");
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
}

function position(event) {
  const rect = drawCanvas.getBoundingClientRect();
  const point = event.touches ? event.touches[0] : event;

  return {
    x: Math.floor((point.clientX - rect.left) * (28 / rect.width)),
    y: Math.floor((point.clientY - rect.top) * (28 / rect.height)),
  };
}

function startDrawing(event) {
  event.preventDefault();
  isDrawing = true;
  hasDrawing = true;
  const point = position(event);
  paint(point);
}

function draw(event) {
  if (!isDrawing) {
    return;
  }

  event.preventDefault();
  const point = position(event);
  paint(point);
}

function stopDrawing() {
  isDrawing = false;
}

function canvasToSmallImage() {
  return gridContext.getImageData(0, 0, 28, 28);
}

function paint(point) {
  const radius = Number(brushRange.value) - 1;
  gridContext.fillStyle = "#111111";

  for (let y = point.y - radius; y <= point.y + radius; y += 1) {
    for (let x = point.x - radius; x <= point.x + radius; x += 1) {
      if (x >= 0 && x < 28 && y >= 0 && y < 28) {
        gridContext.fillRect(x, y, 1, 1);
      }
    }
  }

  renderGrid();
}

function renderGrid() {
  drawContext.imageSmoothingEnabled = false;
  drawContext.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  drawContext.drawImage(gridCanvas, 0, 0, drawCanvas.width, drawCanvas.height);
}

function grayscaleValues(imageData) {
  const values = [];

  for (let index = 0; index < imageData.data.length; index += 4) {
    const red = imageData.data[index];
    const green = imageData.data[index + 1];
    const blue = imageData.data[index + 2];
    values.push(Math.round((red + green + blue) / 3));
  }

  return values;
}

function drawOriginalPreview(imageData) {
  const context = originalPreview.getContext("2d");
  const temporary = document.createElement("canvas");
  temporary.width = 28;
  temporary.height = 28;
  temporary.getContext("2d").putImageData(imageData, 0, 0);
  context.imageSmoothingEnabled = false;
  context.clearRect(0, 0, originalPreview.width, originalPreview.height);
  context.drawImage(temporary, 0, 0, originalPreview.width, originalPreview.height);
}

function drawPattern(canvas, matrix) {
  const context = canvas.getContext("2d");
  const cellSize = canvas.width / 28;

  context.clearRect(0, 0, canvas.width, canvas.height);

  matrix.forEach((row, rowIndex) => {
    row.forEach((value, columnIndex) => {
      context.fillStyle = value === 1 ? "#111111" : "#ffffff";
      context.fillRect(columnIndex * cellSize, rowIndex * cellSize, cellSize, cellSize);
    });
  });
}

function drawSmallPattern(canvas, matrix) {
  const context = canvas.getContext("2d");
  const cellSize = canvas.width / 28;

  context.clearRect(0, 0, canvas.width, canvas.height);

  matrix.forEach((row, rowIndex) => {
    row.forEach((value, columnIndex) => {
      context.fillStyle = value === 1 ? "#111111" : "#ffffff";
      context.fillRect(columnIndex * cellSize, rowIndex * cellSize, cellSize, cellSize);
    });
  });
}

async function loadSamples(digit) {
  const response = await fetch(`/api/samples/${digit}`);
  const result = await response.json();
  sampleGrid.innerHTML = "";

  if (!response.ok) {
    return;
  }

  result.samples.forEach((sample) => {
    const canvas = document.createElement("canvas");
    canvas.width = 56;
    canvas.height = 56;
    canvas.className = "sample-canvas";
    drawSmallPattern(canvas, sample);
    sampleGrid.appendChild(canvas);
  });
}

async function loadTechnicalCards() {
  const response = await fetch("/api/technical-cards");
  const result = await response.json();
  infoCards.innerHTML = "";

  if (!response.ok) {
    return;
  }

  result.cards.forEach((card) => {
    const article = document.createElement("article");
    const title = document.createElement("h2");
    const text = document.createElement("p");

    title.textContent = card.title;
    text.textContent = card.text;
    article.append(title, text);
    infoCards.appendChild(article);
  });
}

async function recoverPattern() {
  if (!hasDrawing) {
    statusMessage.textContent = "Faça um desenho no canvas antes de recuperar.";
    return;
  }

  const smallImage = canvasToSmallImage();
  drawOriginalPreview(smallImage);
  recoverButton.disabled = true;
  recoverButton.textContent = "Processando";
  statusMessage.textContent = "Enviando desenho para a rede...";

  try {
    const response = await fetch("/api/recover", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        image: grayscaleValues(smallImage),
        noiseRatio: Number(noiseRange.value) / 100,
      }),
    });

    const result = await response.json();

    if (!response.ok) {
      symbolResult.textContent = "!";
      statusMessage.textContent = result.error || "Não foi possível processar o desenho.";
      return;
    }

    drawPattern(binaryPreview, result.binarized);
    drawPattern(recoveredPreview, result.recovered);
    symbolResult.textContent = result.symbol;
    statusMessage.textContent = `Símbolo mais próximo encontrado: ${result.symbol}`;
  } catch (error) {
    symbolResult.textContent = "!";
    statusMessage.textContent = "A API não respondeu. Execute com python app.py e acesse http://127.0.0.1:5000.";
  } finally {
    recoverButton.disabled = false;
    recoverButton.textContent = "Recuperar";
  }
}

noiseRange.addEventListener("input", () => {
  noiseValue.value = `${noiseRange.value}%`;
});

brushRange.addEventListener("input", () => {
  brushValue.value = `${brushRange.value} células`;
});

sampleDigitSelect.addEventListener("change", () => {
  loadSamples(sampleDigitSelect.value);
});

drawCanvas.addEventListener("pointerdown", startDrawing);
drawCanvas.addEventListener("pointermove", draw);
drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointerleave", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);
clearButton.addEventListener("click", resetCanvas);
recoverButton.addEventListener("click", recoverPattern);

resetCanvas();
loadSamples(sampleDigitSelect.value);
loadTechnicalCards();
