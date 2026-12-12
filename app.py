
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CABLEGUARD - UNDERGROUND CABLE FAULT SYSTEM
# ==========================================

st.set_page_config(
    page_title="CABLEGUARD",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ CABLEGUARD")
st.subheader("Underground Power Cable Fault Detection")
st.caption("Dual Algorithm | Impedance Based + Travelling Wave")

st.divider()

# ==========================================
# SIDEBAR - USER INPUTS
# ==========================================

st.sidebar.header("Simulation Configuration")

cable_length = st.sidebar.slider(
    "Cable Length (m)",
    500, 5000, 1000, 100
)

fault_distance = st.sidebar.slider(
    "Actual Fault Location (m)",
    50, cable_length - 50, 500, 50
)

fault_type = st.sidebar.selectbox(
    "Select Fault Type",
    ["LG", "LL", "LLG", "3PH", "OPEN"]
)

fault_resistance = st.sidebar.selectbox(
    "Fault Resistance (Ohm)",
    [1, 5, 10, 20, 50]
)

snr = st.sidebar.select_slider(
    "Noise Level (SNR dB)",
    options=[5, 10, 20, 30],
    value=20
)

run = st.sidebar.button(
    "🚀 RUN SIMULATION",
    type="primary",
    use_container_width=True
)

# ==========================================
# FAULT MODELS
# ==========================================

models = {
    "LG": {
        "v": [0.35, 1, 1],
        "i": [2.5, 1, 1]
    },
    "LL": {
        "v": [0.55, 0.55, 1],
        "i": [1.8, 1.8, 1]
    },
    "LLG": {
        "v": [0.30, 0.30, 1],
        "i": [2.5, 2.5, 1]
    },
    "3PH": {
        "v": [0.35, 0.35, 0.35],
        "i": [2.5, 2.5, 2.5]
    },
    "OPEN": {
        "v": [0.10, 1, 1],
        "i": [0.03, 1, 1]
    }
}

# ==========================================
# SIMULATION FUNCTION
# ==========================================

def simulate():

    frequency = 50
    fs = 10000

    t = np.arange(0, 0.1, 1/fs)

    omega = 2*np.pi*frequency

    angles = [
        0,
        -2*np.pi/3,
        2*np.pi/3
    ]

    V = np.array([
        325*np.sin(omega*t+a)
        for a in angles
    ])

    I = np.array([
        15*np.sin(omega*t+a)
        for a in angles
    ])

    model = models[fault_type]

    fault_mask = t >= 0.04

    for p in range(3):

        V[p, fault_mask] *= model["v"][p]
        I[p, fault_mask] *= model["i"][p]

    # RMS features

    pre = (t >= 0.01) & (t < 0.03)
    post = (t >= 0.06) & (t < 0.08)

    def rms(x):
        return np.sqrt(np.mean(x**2))

    vr = np.array([
        rms(V[p, post])/rms(V[p, pre])
        for p in range(3)
    ])

    ir = np.array([
        rms(I[p, post])/rms(I[p, pre])
        for p in range(3)
    ])

    residual = I[0] + I[1] + I[2]

    residual_ratio = (
        rms(residual[post])/np.mean([
            rms(I[p, post]) for p in range(3)
        ])
    )

    # Classification

    if np.min(ir) < 0.20:
        detected = "OPEN"

    elif np.sum(vr < 0.65) == 3:
        detected = "3PH"

    elif np.sum(vr < 0.65) == 2:

        if residual_ratio > 0.65:
            detected = "LLG"
        else:
            detected = "LL"

    elif np.sum(vr < 0.65) == 1:
        detected = "LG"

    else:
        detected = "NORMAL"

    # Impedance estimation
    # Simplified illustrative cable model

    w = 2*np.pi*50

    z = 0.2 + 1j*w*0.8e-3

    z_load = 20 + 1j*w*15e-3

    def z_model(d, rf):

        x = d/cable_length

        before = z*x

        after = z*(1-x) + z_load

        parallel = rf*after/(rf+after)

        return before + parallel

    measured_z = z_model(
        fault_distance,
        fault_resistance
    )

    distances = np.linspace(
        1,
        cable_length-1,
        1000
    )

    assumed_rf = 5

    errors = np.array([
        abs(z_model(d, assumed_rf)-measured_z)
        for d in distances
    ])

    impedance_distance = distances[
        np.argmin(errors)
    ]

    # Travelling wave simulation

    velocity = 160e6

    fs_tw = 20e6

    dt = 1/fs_tw

    tt = np.arange(0, 2*cable_length/velocity + 10e-6, dt)

    incident_time = 2e-6

    sigma = 0.12e-6

    reflection_time = (
        incident_time +
        2*fault_distance/velocity
    )

    incident = np.exp(
        -((tt-incident_time)**2)/(2*sigma**2)
    )

    reflected = -0.65*np.exp(
        -((tt-reflection_time)**2)/(2*sigma**2)
    )

    rng = np.random.default_rng(42)

    signal = incident + reflected

    power = np.mean(signal**2)

    noise_power = power/(10**(snr/10))

    measured = signal + rng.normal(
        0, np.sqrt(noise_power), len(tt)
    )

    # Matched filter

    half = int(round(4*sigma/dt))

    offsets = np.arange(-half, half+1)*dt

    template = -np.exp(
        -(offsets**2)/(2*sigma**2)
    )

    template -= np.mean(template)

    start = np.searchsorted(
        tt, incident_time + 1e-6
    )

    correlation = np.correlate(
        measured[start:], template, mode="valid"
    )

    peak = np.argmax(correlation)

    detected_time = tt[start+peak+half]

    tw_distance = (
        velocity*(detected_time-incident_time)/2
    )

    # Comparison

    difference = abs(
        impedance_distance-tw_distance
    )

    tolerance = 20

    if difference <= tolerance:

        status = "METHODS AGREE"

        combined = (
            impedance_distance+tw_distance
        )/2

    else:

        status = "METHODS DISAGREE"

        combined = None

    return (
        t, V, I, tt, measured,
        incident_time, detected_time,
        detected, impedance_distance,
        tw_distance, combined, status,
        difference, vr, ir
    )


# ==========================================
# MAIN DASHBOARD
# ==========================================

if run:

    data = simulate()

    (
        t, V, I, tt, measured,
        incident_time, detected_time,
        detected, imp, tw, combined,
        status, difference, vr, ir
    ) = data

    st.success("Simulation Executed Successfully")

    # TOP METRICS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Detected Fault",
        detected
    )

    c2.metric(
        "Impedance Distance",
        f"{imp:.2f} m"
    )

    c3.metric(
        "Travelling Wave",
        f"{tw:.2f} m"
    )

    c4.metric(
        "Method Difference",
        f"{difference:.2f} m"
    )

    st.divider()

    # FINAL REPORT

    st.header("📊 Final Fault Report")

    r1, r2 = st.columns(2)

    with r1:

        st.write("**Input Parameters**")

        st.write("Cable Length:", cable_length, "m")
        st.write("Actual Fault:", fault_type)
        st.write("Actual Distance:", fault_distance, "m")
        st.write("Fault Resistance:", fault_resistance, "Ohm")
        st.write("SNR:", snr, "dB")

    with r2:

        st.write("**Detection Results**")

        st.write("Detected Type:", detected)

        st.write("Classification:",
                 "Correct" if detected == fault_type else "Incorrect")

        st.write("Method Status:", status)

        if combined is not None:
            st.write("Combined Distance:",
                     f"{combined:.2f} m")
        else:
            st.warning("Combined distance not reported.")

    # VOLTAGE GRAPH

    st.divider()

    st.header("⚡ Three Phase Voltage Waveforms")

    fig, ax = plt.subplots(figsize=(12, 4))

    for p, name in enumerate(
        ["Phase A", "Phase B", "Phase C"]
    ):

        ax.plot(t, V[p], label=name)

    ax.axvline(
        0.04,
        color="black",
        linestyle="--",
        label="Fault Event"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Voltage (V)")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # CURRENT GRAPH

    st.header("🔌 Three Phase Current Waveforms")

    fig, ax = plt.subplots(figsize=(12, 4))

    for p, name in enumerate(
        ["Phase A", "Phase B", "Phase C"]
    ):

        ax.plot(t, I[p], label=name)

    ax.axvline(
        0.04,
        color="black",
        linestyle="--"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Current (A)")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # TRAVELLING WAVE GRAPH

    st.header("📡 Travelling Wave Reflection Analysis")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(tt*1e6, measured, label="Measured Signal")

    ax.axvline(
        incident_time*1e6,
        color="green",
        linestyle="--",
        label="Incident Wave"
    )

    ax.axvline(
        detected_time*1e6,
        color="red",
        linestyle="--",
        label="Detected Reflection"
    )

    ax.set_xlabel("Time (microseconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # COMPARISON GRAPH

    st.header("📈 Both Algorithm Comparison")

    fig, ax = plt.subplots(figsize=(9, 4))

    labels = ["Actual", "Impedance", "Travelling Wave"]

    values = [fault_distance, imp, tw]

    ax.bar(labels, values)

    ax.set_ylabel("Distance (m)")
    ax.grid(axis="y")

    st.pyplot(fig)
    plt.close(fig)

    # FEATURE TABLE

    st.header("Fault Measurement Features")

    feature_df = pd.DataFrame({
        "Phase": ["A", "B", "C"],
        "Voltage Ratio": vr,
        "Current Ratio": ir
    })

    st.dataframe(
        feature_df.round(3),
        use_container_width=True
    )

    # DOWNLOAD REPORT

    report = pd.DataFrame([{
        "Actual Fault": fault_type,
        "Detected Fault": detected,
        "Actual Distance": fault_distance,
        "Impedance Estimate": imp,
        "Travelling Wave Estimate": tw,
        "Combined Estimate": combined,
        "Method Difference": difference,
        "SNR": snr,
        "Status": status
    }])

    csv = report.to_csv(index=False)

    st.download_button(
        "📥 Download Fault Report (CSV)",
        csv,
        file_name="CABLEGUARD_Report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Configure the simulation parameters "
        "from the sidebar and click RUN SIMULATION."
    )

    st.markdown("""
    ### System Capabilities

    - Three-phase voltage and current simulation
    - Automatic fault classification
    - Impedance-based distance estimation
    - Travelling-wave reflection analysis
    - Dual-method comparison
    - Downloadable fault report
    """)
