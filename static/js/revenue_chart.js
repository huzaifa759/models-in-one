(function () {
    const dataEl = document.getElementById("chart-data");
    const canvas = document.getElementById("revenue-chart");
    if (!dataEl || !canvas) return;

    const chartData = JSON.parse(dataEl.textContent);
    const forecastStart = chartData.forecast_start;

    // split regression line into history vs forecast for styling
    const historicalFit = chartData.regression.map((value, index) =>
        index < forecastStart ? value : null
    );
    const forecastLine = chartData.regression.map((value, index) =>
        index >= forecastStart - 1 ? value : null
    );

    new Chart(canvas, {
        type: "line",
        data: {
            labels: chartData.labels,
            datasets: [
                {
                    label: "Actual revenue",
                    data: chartData.actual,
                    borderColor: "#1e2a24",
                    backgroundColor: "#1e2a24",
                    tension: 0.2,
                    pointRadius: 3,
                },
                {
                    label: "Seasonal regression (fit)",
                    data: historicalFit,
                    borderColor: "#3d6b8e",
                    backgroundColor: "#3d6b8e",
                    tension: 0.2,
                    pointRadius: 0,
                },
                {
                    label: "Forecast",
                    data: forecastLine,
                    borderColor: "#b85c38",
                    backgroundColor: "#b85c38",
                    borderDash: [6, 4],
                    tension: 0.2,
                    pointRadius: 4,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: "bottom",
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            const value = context.parsed.y;
                            if (value === null) return null;
                            return context.dataset.label + ": $" + value.toLocaleString();
                        },
                    },
                },
            },
            scales: {
                y: {
                    ticks: {
                        callback: function (value) {
                            return "$" + value.toLocaleString();
                        },
                    },
                },
            },
        },
    });
})();
