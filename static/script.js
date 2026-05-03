// static/script.js

// Get HTML elements
const chatForm = document.getElementById("chat-form");

const userInput = document.getElementById("user-input");

const chatMessages = document.getElementById("chat-messages");


// ==============================
// Add Message To Chat Window
// ==============================

function addMessage(message, sender){

    // Create div element
    const messageDiv = document.createElement("div");

    // Add general message class
    messageDiv.classList.add("message");

    // Add sender-specific class
    if(sender === "user"){
        messageDiv.classList.add("user-message");
    }
    else{
        messageDiv.classList.add("bot-message");
    }

    // Insert message text
    messageDiv.innerHTML = message;

    // Add message to chat window
    chatMessages.appendChild(messageDiv);

    // Auto-scroll to latest message
    chatMessages.scrollTop = chatMessages.scrollHeight;
}


// ==============================
// Send Message To Backend
// ==============================

async function sendMessage(message){

    try{

        // Send POST request to backend
        const response = await fetch("/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })
        });

        // Convert response to JSON
        const data = await response.json();

        // Display bot response
        addMessage(data.response, "bot");

    }
    catch(error){

        console.error("Error:", error);

        addMessage(
            "Error connecting to backend.",
            "bot"
        );
    }
}


// ==============================
// Form Submit Event
// ==============================

chatForm.addEventListener("submit", async function(event){

    // Prevent page reload
    event.preventDefault();

    // Get user message
    const message = userInput.value.trim();

    // Stop empty messages
    if(message === ""){
        return;
    }

    // Display user message
    addMessage(message, "user");

    // Clear input field
    userInput.value = "";

    // Send to backend
    await sendMessage(message);

});