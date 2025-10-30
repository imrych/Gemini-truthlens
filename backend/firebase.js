// Import required Firebase SDKs
import { initializeApp } from "https://www.gstatic.com/firebasejs/12.3.0/firebase-app.js";
import { getAuth, createUserWithEmailAndPassword, signInWithEmailAndPassword, signOut, onAuthStateChanged, deleteUser, sendPasswordResetEmail, updateEmail, updatePassword } from "https://www.gstatic.com/firebasejs/12.3.0/firebase-auth.js";
import { getFirestore, setDoc, doc, getDoc, deleteDoc, updateDoc } from "https://www.gstatic.com/firebasejs/12.3.0/firebase-firestore.js";
import { getStorage, ref, deleteObject, uploadBytes, getDownloadURL } from "https://www.gstatic.com/firebasejs/12.3.0/firebase-storage.js";

// --- Firebase Configuration ---
const firebaseConfig = {
  apiKey: "AIzaSyBKvXnmrDPrR2MBk_A0MOdIFNIRqREc8jo",
  authDomain: "truthlens-d4bbb.firebaseapp.com",
  projectId: "truthlens-d4bbb",
  storageBucket: "truthlens-d4bbb.firebasestorage.app",
  messagingSenderId: "282243147073",
  appId: "1:282243147073:web:2fdf958383a2928bde2dc0"
};

// Initialize Firebase services
const app = initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app, "truthlens"); 
const storage = getStorage(app);

// Login function
async function loginUser(email, password) {
  try {
    const userCredential = await signInWithEmailAndPassword(auth, email, password);
    const user = userCredential.user;
    window.location.replace("/User/dashboard.html");
    return user;
  } catch (error) {
    throw error; 
  }
}

// Function to delete a user's account
async function deleteCurrentUserAccount() {
  const user = auth.currentUser;
  if (!user) throw new Error("No user is currently signed in.");

  try {
    const userDocRef = doc(db, "users", user.uid);
    const userDoc = await getDoc(userDocRef);
    if (userDoc.exists()) {
      const userData = userDoc.data();
      if (userData.profilePicUrl) {
        const fileRef = ref(storage, userData.profilePicUrl);
        await deleteObject(fileRef);
      }
    }
    await deleteDoc(doc(db, "users", user.uid));
    await deleteUser(user);
    window.location.replace("/index.html");
  } catch (error) {
    console.error("Error deleting user account:", error);
    alert("Could not delete account. Please log out and log in again, then retry.");
    throw error;
  }
}

// Function to send a password reset email
async function sendResetPasswordEmail(email) {
  try {
    await sendPasswordResetEmail(auth, email);
  } catch (error) {
    console.error("Error sending password reset email:", error);
    throw error;
  }
}

// Function to update a user's profile data, including password
async function updateUserProfile(updateData, newPassword = null, newImageFile = null) {
  const user = auth.currentUser;
  if (!user) throw new Error("No user is currently signed in.");

  const userDocRef = doc(db, "users", user.uid);

  // 1. Handle Profile Picture Update
  if (newImageFile) {
    const userDoc = await getDoc(userDocRef);
    if (userDoc.exists() && userDoc.data().profilePicUrl) {
      try {
        const oldImageRef = ref(storage, userDoc.data().profilePicUrl);
        await deleteObject(oldImageRef);
      } catch (error) {
        console.warn("Could not delete old profile picture:", error.code);
      }
    }
    const newImageRef = ref(storage, `User's Profile Picture/${user.uid}/${newImageFile.name}`);
    const snapshot = await uploadBytes(newImageRef, newImageFile);
    updateData.profilePicUrl = await getDownloadURL(snapshot.ref);
  }

  // 2. Handle Email Update (requires recent sign-in)
  if (updateData.email && updateData.email !== user.email) {
    try {
      await updateEmail(user, updateData.email);
    } catch (error) {
      console.error("Error updating email in Auth:", error);
      alert("Updating your email requires you to have logged in recently. Please log out and log back in to change your email address.");
      throw new Error("Email update failed due to re-authentication requirement.");
    }
  }

  // 3. Handle Password Update (requires recent sign-in)
  if (newPassword) {
    try {
      await updatePassword(user, newPassword);
    } catch (error) {
      console.error("Error updating password:", error);
      alert("Updating your password requires you to have logged in recently. Please log out and log back in to change your password.");
      throw new Error("Password update failed due to re-authentication requirement.");
    }
  }

  // 4. Update the user's document in Firestore (if there's anything to update)
  if (Object.keys(updateData).length > 0) {
    await updateDoc(userDocRef, updateData);
  }

  return updateData;
}


// Validation functions
function validateName(name) {
  const namePattern = /^[a-zA-Z\s]+$/;
  return namePattern.test(name);
}

function validatePassword(password) {
  const passwordPattern = /^(?=.*[A-Z])(?=.*[!@#$%^&*(),.?":{}|<>])(?=.*\d).+$/;
  return passwordPattern.test(password);
}

// =================================================================
// NEW: The only function you need for the navbar
// =================================================================
export async function loadAndInitializeNavbar() {
  // 1. Find the placeholder on the page
  const navbarContainer = document.getElementById('navbar-container');
  if (!navbarContainer) {
    console.error('Navbar container not found!');
    return;
  }

  try {
    // 2. Fetch the navbar HTML
    const response = await fetch('/pages/navbar.html');
    const html = await response.text();
    navbarContainer.innerHTML = html;

    // 3. Now that the HTML is loaded, make it interactive
    const userMenu = document.getElementById("userMenu");
    const logoutBtn = document.getElementById("logoutBtn");

    if (userMenu) {
        userMenu.addEventListener("click", (e) => {
            if (e.target.closest('#user-icon-container')) {
                e.stopPropagation();
                userMenu.classList.toggle("active");
            }
        });
        document.addEventListener("click", (e) => {
            if (!userMenu.contains(e.target)) {
                userMenu.classList.remove("active");
            }
        });
    }

    if (logoutBtn) {
        logoutBtn.addEventListener("click", async (e) => {
            e.preventDefault();
            await signOut(auth);
            window.location.replace("/index.html");
        });
    }

    // 4. Fetch and display user profile picture
    onAuthStateChanged(auth, async (user) => {
        if (user) {
            const userIconContainer = document.getElementById('user-icon-container');
            const userDoc = await getDoc(doc(db, "users", user.uid));
            if (userDoc.exists() && userDoc.data().profilePicUrl) {
                userIconContainer.innerHTML = `<img src="${userDoc.data().profilePicUrl}" alt="User Profile" class="user-icon">`;
            }
        } else {
            // Optional: redirect if user is not logged in on a protected page
            // window.location.replace("/pages/login.html");
        }
    });

  } catch (error) {
    console.error("Failed to load navbar:", error);
  }
}

// Make sure all necessary functions and objects are exported.
export { 
  auth, 
  db, 
  storage, 
  loginUser, 
  deleteCurrentUserAccount, 
  sendResetPasswordEmail, 
  updateUserProfile, 
  validateName, 
  validatePassword 
};