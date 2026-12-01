document.addEventListener("DOMContentLoaded", () => {
    // Mark active sidebar link
    const links = document.querySelectorAll(".sidebar-nav a");
    links.forEach(link => {
        if (link.getAttribute("href") === window.location.pathname) {
            link.classList.add("active");
        }
    });

    // Auto-submit search form on genre change
    const genreSelect = document.getElementById("genre-filter");
    if (genreSelect) {
        genreSelect.addEventListener("change", () => {
            genreSelect.closest("form").submit();
        });
    }

    // Confirm before deleting a book
    document.querySelectorAll(".delete-form").forEach(form => {
        form.addEventListener("submit", e => {
            if (!confirm("Remove this book from the library?")) {
                e.preventDefault();
            }
        });
    });

    // Trigger ML prediction when title+description are filled
    const predictBtn = document.getElementById("predict-btn");
    if (predictBtn) {
        predictBtn.addEventListener("click", async () => {
            const title = document.getElementById("title").value.trim();
            const desc  = document.getElementById("description").value.trim();
            if (!title && !desc) {
                alert("Enter a title or description to predict the genre.");
                return;
            }
            predictBtn.textContent = "Predicting...";
            predictBtn.disabled = true;
            try {
                const res = await fetch("/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ title, description: desc })
                });
                const data = await res.json();
                if (data.genre) {
                    document.getElementById("genre").value = data.genre;
                    const info = document.getElementById("predict-info");
                    if (info) {
                        info.textContent = `Suggested: ${data.genre} (${Math.round(data.confidence * 100)}% confidence)`;
                        info.style.display = "block";
                    }
                }
            } catch {
                alert("Could not reach the model. Make sure the model is trained first.");
            } finally {
                predictBtn.textContent = "Auto-detect Genre";
                predictBtn.disabled = false;
            }
        });
    }
});
