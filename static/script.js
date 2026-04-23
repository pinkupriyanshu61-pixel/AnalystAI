document.getElementById("analyzeForm").addEventListener("submit", async function (event) {

    event.preventDefault();

    const formData = new FormData(this);
    const resultDiv = document.getElementById("result");

    // Loading UI
    resultDiv.innerHTML = `
        <p>Analyzing your dataset... ⏳</p>
        <div style="width:100%;background:#ddd;height:10px;border-radius:5px;">
            <div style="width:70%;height:10px;background:#4CAF50;"></div>
        </div>
    `;

    try {

        const response = await fetch("/analyze", {
            method: "POST",
            body: formData
        });

        // ❌ No JSON anymore
        // const data = await response.json();

        // ✅ Get HTML dashboard
        const html = await response.text();

        // Replace full page with dashboard
        document.open();
        document.write(html);
        document.close();

    } catch (err) {

        console.error(err);

        resultDiv.innerHTML = `
            <span style="color:red;">
                ❌ Something went wrong while analyzing the data.
            </span>
        `;
    }

});