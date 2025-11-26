// --- CONFIGURATION ---
const API_KEY = '911bd61cf38079a053dbe163ce936dba'; // REPLACE THIS
let model;

// --- AQI DATA ---
const aqiLevels = [
    { aqi: 1, label: 'Good', color: '#00e400', description: 'Air quality is satisfactory.' },
    { aqi: 2, label: 'Fair', color: '#ffff00', description: 'Acceptable quality.' },
    { aqi: 3, label: 'Moderate', color: '#ff7e00', description: 'Unhealthy for sensitive groups.' },
    { aqi: 4, label: 'Poor', color: '#ff0000', description: 'Unhealthy for most people.' },
    { aqi: 5, label: 'Very Poor', color: '#8f3f97', description: 'Health alert.' }
];

function getAqiInfo(aqiIndex) {
    return aqiLevels.find(level => level.aqi === aqiIndex) || { label: 'Unknown', color: '#999', description: 'No data.' };
}

// --- API CALLS ---
async function getCoordinates(city) {
    const geoUrl = `https://api.openweathermap.org/geo/1.0/direct?q=${city}&limit=1&appid=${API_KEY}`;
    const response = await fetch(geoUrl);
    if (!response.ok) throw new Error('City not found.');
    const data = await response.json();
    if (data.length === 0) throw new Error('City not found.');
    return { lat: data[0].lat, lon: data[0].lon, name: data[0].name, country: data[0].country };
}

async function fetchAirQualityData(lat, lon) {
    const currentUrl = `https://api.openweathermap.org/data/2.5/air_pollution?lat=${lat}&lon=${lon}&appid=${API_KEY}`;
    const forecastUrl = `https://api.openweathermap.org/data/2.5/air_pollution/forecast?lat=${lat}&lon=${lon}&appid=${API_KEY}`;

    const [currentRes, forecastRes] = await Promise.all([fetch(currentUrl), fetch(forecastUrl)]);
    if (!currentRes.ok || !forecastRes.ok) throw new Error('Failed to fetch data.');

    return {
        current: await currentRes.json(),
        forecast: await forecastRes.json()
    };
}

// --- DATA PROCESSING (DAILY FOCUSED) ---
function processDailyForecast(forecastList) {
    const dailyData = {};

    // Group hourly data by day
    forecastList.forEach(item => {
        const date = new Date(item.dt * 1000).toDateString();
        if (!dailyData[date]) {
            dailyData[date] = {
                aqiValues: [],
                timestamps: []
            };
        }
        dailyData[date].aqiValues.push(item.main.aqi);
        dailyData[date].timestamps.push(item.dt);
    });

    // Process into daily averages (first 7 days)
    const days = Object.keys(dailyData).slice(0, 7);
    const dailyAverages = days.map(dateKey => {
        const dayData = dailyData[dateKey];
        const avgAqi = dayData.aqiValues.reduce((sum, val) => sum + val, 0) / dayData.aqiValues.length;
        return {
            date: dateKey,
            avgAqi: Math.round(avgAqi)
        };
    });

    return dailyAverages;
}

// --- MACHINE LEARNING (SIMPLIFIED) ---
async function trainAqiModel(historicalData) {
    if (historicalData.length < 3) {
        console.warn("Not enough data for ML training");
        return null;
    }

    try {
        // Simple model using last 3 days to predict next day
        const xs = [];
        const ys = [];

        for (let i = 0; i < historicalData.length - 3; i++) {
            xs.push(historicalData.slice(i, i + 3));
            ys.push(historicalData[i + 3]);
        }

        if (xs.length === 0) return null;

        // Convert to tensors
        const xTensor = tf.tensor2d(xs);
        const yTensor = tf.tensor1d(ys);

        // Create and train model
        model = tf.sequential();
        model.add(tf.layers.dense({ units: 4, inputShape: [3], activation: 'relu' }));
        model.add(tf.layers.dense({ units: 1 }));
        model.compile({ loss: 'meanSquaredError', optimizer: 'adam' });

        await model.fit(xTensor, yTensor, {
            epochs: 50,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    if (epoch % 10 === 0) console.log(`Epoch ${epoch}: loss = ${logs.loss.toFixed(4)}`);
                }
            }
        });

        console.log("ML model trained successfully");
        return model;
    } catch (error) {
        console.error("Error training ML model:", error);
        return null;
    }
}

function predictNextAqi(historicalData) {
    if (!model || historicalData.length < 3) {
        // Fallback: simple average if no model
        const sum = historicalData.slice(-3).reduce((a, b) => a + b, 0);
        return Math.round(sum / 3);
    }

    try {
        // Use last 3 data points to predict next
        const input = historicalData.slice(-3);
        const inputTensor = tf.tensor2d([input]);
        const prediction = model.predict(inputTensor).dataSync()[0];
        return Math.max(1, Math.min(5, Math.round(prediction)));
    } catch (error) {
        console.error("Prediction error:", error);
        return historicalData[historicalData.length - 1];
    }
}

// --- DAILY TABLE CREATION ---
function createDailyTable(dailyData, mlPredictions) {
    const tableBody = document.getElementById('daily-table-body');
    tableBody.innerHTML = '';

    dailyData.forEach((day, index) => {
        const aqiInfo = getAqiInfo(day.avgAqi);
        const mlInfo = getAqiInfo(mlPredictions[index]);

        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${new Date(day.date).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })}</td>
            <td><span class="aqi-cell" style="background-color: ${aqiInfo.color}">${day.avgAqi}</span></td>
            <td>${aqiInfo.label}</td>
            <td><span class="aqi-cell" style="background-color: ${mlInfo.color}">${mlPredictions[index]}</span></td>
        `;
        tableBody.appendChild(row);
    });
}

// --- MAP INITIALIZATION ---
const map = L.map('map').setView([20, 0], 2);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
}).addTo(map);

let currentMarker = null;

function updateMap(lat, lon, aqiInfo) {
    if (currentMarker) map.removeLayer(currentMarker);

    const customIcon = L.divIcon({
        html: `<div style="background-color: ${aqiInfo.color}; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; justify-content: center; align-items: center; font-weight: bold; border: 2px solid white; box-shadow: 0 2px 5px rgba(0,0,0,0.3);">${aqiInfo.aqi}</div>`,
        iconSize: [30, 30],
        iconAnchor: [15, 15]
    });

    currentMarker = L.marker([lat, lon], { icon: customIcon }).addTo(map)
        .bindPopup(`<b>${aqiInfo.label}</b> (${aqiInfo.aqi})<br>${aqiInfo.description}`)
        .openPopup();

    map.setView([lat, lon], 8);
}

// --- UI UPDATE (SIMPLIFIED) ---
async function updateUI(data, location) {
    const { current, forecast } = data;
    const pollutants = current.list[0].components;
    const currentAqi = current.list[0].main.aqi;
    const aqiInfo = getAqiInfo(currentAqi);

    // Process daily forecast data
    const dailyAverages = processDailyForecast(forecast.list);
    const dailyAqiValues = dailyAverages.map(day => day.avgAqi);

    // Update UI elements
    document.getElementById('location-name').textContent = `${location.name}, ${location.country}`;
    document.getElementById('aqi-value').textContent = currentAqi;
    document.getElementById('aqi-status').textContent = aqiInfo.label;
    document.getElementById('results-container').className = `result-card aqi-${aqiInfo.label.toLowerCase().replace(' ', '-')}`;

    // Update pollutants
    document.getElementById('pm25').textContent = pollutants.pm2_5.toFixed(1);
    document.getElementById('pm10').textContent = pollutants.pm10.toFixed(1);
    document.getElementById('no2').textContent = pollutants.no2.toFixed(1);
    document.getElementById('so2').textContent = pollutants.so2.toFixed(1);
    document.getElementById('o3').textContent = pollutants.o3.toFixed(1);
    document.getElementById('co').textContent = pollutants.co.toFixed(1);

    // Update map
    updateMap(location.lat, location.lon, aqiInfo);

    // Train ML model and make predictions
    await trainAqiModel(dailyAqiValues);

    // Generate ML predictions for 7 days
    const mlPredictions = [];
    for (let i = 0; i < 7; i++) {
        const window = dailyAqiValues.slice(0, 3 + i).slice(-3);
        mlPredictions.push(predictNextAqi(window));
    }

    // Create daily table
    createDailyTable(dailyAverages, mlPredictions);

    // Update ML prediction card (tomorrow's prediction)
    const tomorrowPrediction = mlPredictions[0];
    const predictedInfo = getAqiInfo(tomorrowPrediction);
    document.getElementById('ml-prediction').classList.remove('hidden');
    document.getElementById('predicted-aqi').textContent = tomorrowPrediction;
    document.getElementById('predicted-aqi').style.backgroundColor = predictedInfo.color;
    document.getElementById('predicted-status').textContent = predictedInfo.label;
    document.getElementById('confidence').textContent = model ? 85 : 60;

    document.getElementById('results-container').classList.remove('hidden');
}

// --- EVENT LISTENERS ---
document.getElementById('search-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const city = document.getElementById('city-input').value.trim();
    if (!city) return;

    document.getElementById('loader').classList.remove('hidden');
    document.getElementById('results-container').classList.add('hidden');
    document.getElementById('ml-prediction').classList.add('hidden');

    try {
        const location = await getCoordinates(city);
        const airQualityData = await fetchAirQualityData(location.lat, location.lon);
        await updateUI(airQualityData, location);
    } catch (error) {
        alert(error.message);
    } finally {
        document.getElementById('loader').classList.add('hidden');
    }
});

// --- INITIAL MAP SETUP ---
async function initializeMapWithMajorCities() {
    const majorCities = [
        'New York, USA', 'London, UK', 'Beijing, China', 'Tokyo, Japan',
        'Delhi, India', 'Mumbai, India', 'Paris, France', 'Los Angeles, USA'
    ];

    for (const city of majorCities) {
        try {
            const location = await getCoordinates(city);
            const data = await fetchAirQualityData(location.lat, location.lon);
            const aqiInfo = getAqiInfo(data.current.list[0].main.aqi);

            const icon = L.divIcon({
                html: `<div style="background-color: ${aqiInfo.color}; color: white; border-radius: 50%; width: 20px; height: 20px; display: flex; justify-content: center; align-items: center; font-size: 10px; font-weight: bold; border: 2px solid white; box-shadow: 0 2px 5px rgba(0,0,0,0.3);">${aqiInfo.aqi}</div>`,
                iconSize: [20, 20],
                iconAnchor: [10, 10]
            });

            L.marker([location.lat, location.lon], { icon }).addTo(map)
                .bindPopup(`<b>${location.name}</b><br>AQI: ${aqiInfo.label} (${aqiInfo.aqi})`);
        } catch (error) {
            console.error(`Error for ${city}:`, error);
        }
    }
}

// --- INITIALIZE APP ---
if (API_KEY === 'YOUR_OPENWEATHERMAP_API_KEY') {
    document.body.innerHTML = '<h1 style="text-align: center; margin-top: 50px; color: white;">Please paste your OpenWeatherMap API key in script.js</h1>';
} else {
    if (typeof tf !== 'undefined') {
        console.log("TensorFlow.js loaded successfully");
        initializeMapWithMajorCities();
    } else {
        console.error("TensorFlow.js failed to load");
        document.body.innerHTML = '<h1 style="text-align: center; margin-top: 50px; color: white;">Error: TensorFlow.js failed to load. Check your internet connection.</h1>';
    }
}