# FR-Net: Learning Robust Quadrupedal Fall Recovery on Challenging Terrains through Mass-Contact Prediction

Yidan Lu*, Yinzhao Dong*, Jiahui Zhang, Ji Ma, Peng Lu†

Abstract—Fall recovery for legged robots remains challenging, particularly on complex terrains where traditional controllers fail due to incomplete terrain perception and uncertain interactions. We present FR-Net, a learning-based framework that enables quadrupedal robots to recover from arbitrary fall poses across diverse environments. Central to our approach is a Mass-Contact Predictor network that estimates the robot's mass distribution and contact states from limited sensory inputs, facilitating effective recovery strategies. Our carefully designed reward functions ensure safe recovery even on steep stairs without dangerous rolling motions common to existing methods. Trained entirely in simulation using privileged learning, our framework guides policy learning without requiring explicit terrain data during deployment. We demonstrate the generalization capabilities of FR-Net across different quadrupedal platforms in simulation and validate its performance through extensive real-world experiments on the Go2 robot in 10 challenging scenarios. Our results indicate that explicit mass-contact prediction is key to robust fall recovery, offering a promising direction for generalizable quadrupedal skills.

Index Terms—Reinforcement learning, legged robots, failure detection and recovery.

# I. INTRODUCTION

THE diversity and unpredictability of complex terrains, such as steep slopes, cantilever beams, and gaps, pose significant challenges to the locomotion of legged robots [1]–[6]. These environments can cause falls due to intricate and uneven surfaces that alter balance and stability. Therefore, the ability of a robot to autonomously recover from falls is of paramount practical significance. It not only enhances the efficiency of task completion by reducing downtime but also ensures the safety of the robot by preventing further slips or tumbles that could lead to damage. In mission-critical applications such as search and rescue or exploration in hazardous environments, the capability to recover autonomously from falls becomes even more crucial. This ability allows robots to continue their tasks without human intervention, saving valuable time and resources. In dangerous areas, this capability

Manuscript received: December 31, 2024; Revised: March 27, 2025; Accepted April 24, 2025.

This paper was recommended for publication by Editor Jens Kober upon evaluation of the Associate Editor and Reviewers' comments. This work was supported by the General Research Fund under Grant 17204222, and in part by the Seed Fund for Collaborative Research and General Funding Scheme-HKU-TCL Joint Research Center for Artificial Intelligence.

The authors are with the Adaptive Robotic Controls Lab (ArcLab), Department of Mechanical Engineering, The University of Hong Kong, Hong Kong SAR, China. ydlu@connect.hku.hk, dongyz@connect.hku.hk, holmesz@connect.hku.hk, maji@connect.hku.hk.

* Equal Contribution. † Corresponding author: lupeng@hku.hk,

The supplementary video is available at https://youtu.be/rG1Zf7IwJdc

Digital Object Identifier (DOI): 10.1109/LRA.2025.3569117

![](images/0af3cbc98eeb156c9c02d802e713588f81eb2d15a6039c1f0b3b6398019ba1fd.jpg)  
Fig. 1: Go2 quadrupedal robot recovering from prone positions across various terrains: (a) Grass field, (b) Small stones, (c) Simple stairs, (d) Messy floor, (e) Uneven terrain, (f) Foam cushion, (g) Discrete obstacles, (h) Air beams, (i) Solid gaps, (j) Risky gaps, and (k) Stiff stairs. Columns show recovery phases over time.

can prevent further accidents, thereby safeguarding both the robot and the mission success [7]-[9]. The challenges are further complicated by the diverse nature of fall scenarios, from simple tumbles to complex situations involving multiple contact points, each requiring different recovery strategies.

Current methodologies addressing autonomous fall recovery can be broadly categorized into model-based and learning-based approaches. Currently, model-based approaches predominantly rely on simplified models and predefined contact points, rendering them ineffective in managing non-smooth

dynamic contact scenarios [10], [11]. This limitation restricts the ability of robots to recover autonomously from falls in complex terrains. In contrast, learning-based methods, particularly those employing deep reinforcement learning (DRL), have demonstrated strong performance in recovery tasks on flat or moderately uneven terrains. However, these approaches still exhibit shortcomings in developing effective recovery strategies for highly irregular and unpredictable terrains [12]–[14]. These developments underscore the potential of DRL-based approaches to overcome the inherent limitations of traditional model-based methods, offering more flexible and resilient solutions for autonomous fall recovery in a wide array of unpredictable and complex environments.

In this paper, we propose Fall Recovery Network (FR-Net), a learning-based framework that integrates a mass-contact predictor network with meticulously designed reward functions. FR-Net aims to enhance the fall recovery capabilities of quadrupedal robots in challenging terrains. The key contributions of this work are threefold:

- A novel Mass-Contact Predictor network architecture that effectively estimates robot state from limited sensory inputs, enabling robust recovery strategy generation across diverse terrains.

- A carefully designed reward function that, combined with our framework, ensures safe recovery motions even on steep terrains without dangerous rolling behaviors that plague existing approaches.

- Comprehensive validation of our framework's generalization capabilities through cross-platform testing in simulation (Go2, Spot, Lite3, et al.) and extensive real-world experiments on the Go2 robot, demonstrating superior recovery performance across challenging scenarios.

# II. RELATED WORK

# A. Model-Based Fall Recovery for Quadruped Robots

Model-based methods rely on dynamic models and control algorithms to design recovery strategies. For instance, Yang et al. [15] proposed a fall prediction model to identify potential falls during locomotion, allowing for proactive recovery actions. Khorram et al. [10] developed balance recovery strategies using simplified models of bipedal robots. While these approaches can be effective in controlled settings, they often depend on simplified models and predefined contact points, limiting their adaptability to complex and unpredictable terrains. Additionally, traditional optimal control algorithms may struggle with non-smooth dynamics and unexpected contact scenarios that occur during falls.

# B. Learning-Based Fall Recovery for Legged Robots

Learning-based methods, particularly those utilizing deep reinforcement learning (DRL), have shown promise in handling the complexities of fall recovery without explicit modeling of collision dynamics [13], [16], [17], [18]. Hwangbo et al. [7] demonstrated that DRL can be used to learn dynamic motor skills for quadrupedal robots, including recovery maneuvers on flat terrains. Lee et al. [12] further developed

robust recovery controllers for quadrupedal robots using deep reinforcement learning, enabling effective getting-up behaviors from arbitrary fallen configurations. Smith et al. [19] developed a recovery controller serving as a reset mechanism for locomotion policies, but it remains primarily effective on flat surfaces. Nahrendra et al. [14] proposed DreamRiser, a robust all-terrain recovery motion control framework for quadrupedal robots that leverages learned terrain imagination. More recent efforts, such as the DribbleBot system [20], showcased recovery capabilities on various outdoor surfaces like sand and gravel. Ma et al. [21] proposed an arm-assisted framework for fall damage reduction and recovery in legged mobile manipulators. Scalise et al. [22] developed a StudentTeacher RL approach for quadruped self-righting on flat, rough, and inclined surfaces.

While multi-sensor systems incorporating cameras and LiDARs can enhance environmental awareness [23], [24], they require additional hardware that may be vulnerable during falls. Alternative approaches focus on leveraging proprioceptive information and interaction forces to estimate terrain properties [25], but they often struggle to accurately perceive and interpret complex environmental features. Despite these advancements, a significant gap remains in developing robust recovery strategies for highly challenging terrains, such as steep stairs, cantilever beams, and gaps. Existing methods may not adequately handle the diverse physical properties and complex geometries encountered in these scenarios, highlighting the need for approaches that can adapt to a wide range of environmental conditions while maintaining reliable perception capabilities.

# III. QUADRUPEDAL FALL RECOVERY CONTROLLER

As shown in Fig. 2, we propose FR-Net that enables quadrupedal robots to perform effective fall recovery in complex scenarios. The FR-Net consists of three sub-networks: Mass-Contact Predictor Network, Actor Network, and Critic Network. These components work together to achieve real-time adaptation to various terrains and robot dynamics. Next, each part of the controller will be discussed in detail.

# A. Asymmetric Actor-Critic Network

Certain privileged information is vital for fall recovery tasks. For instance, on highly sloped terrains, the position of the robot's center of mass relative to its support polygon is essential for maintaining stability, as even the slightest deviations can lead to uncontrollable rolling. In discontinuous gaps, accurate terrain perception is vital for safe foot placement and preventing potential falls into voids. Thus, the fall recovery problem of the quadrupedal robot can be formulated as a Partially Observable Markov Decision Process (POMDP) [26]. Accordingly, our controller adopts the asymmetric actor-critic structure for terrain-aware robot learning, enabling more effective exploration under high-dimensional spaces of legged robots. The actor and critic learn from distinct objectives: the former aims to maximize expected rewards, while the latter minimizes the difference between predicted and actual values.

![](images/e1a546317ec09bcbfd99c793fb3fb6d9550b6ad7fa3701d729b857322585480c.jpg)  
Fig. 2: Overview of the FR-Net framework. Trained on morphological dogs could be deployed on multiple platforms.

1) Actor network: The actor network  $\pi_{\theta}(\pmb{a}_t|\pmb{p}_t)$  is parameterized by  $\theta$  and maps the augmented state  $\pmb{p}_t \in \mathbb{R}^{75}$  to control actions  $\pmb{a}_t \in \mathbb{R}^{12}$ , i.e.

$$
\boldsymbol {p} _ {t} = \left[ \begin{array}{l l l l} \boldsymbol {o} _ {t} & \hat {\boldsymbol {m}} _ {t} & \hat {\boldsymbol {c}} _ {t} & \hat {\boldsymbol {z}} _ {t} \end{array} \right] ^ {T} \tag {1}
$$

where the proprioceptive observation  $\boldsymbol{o}_t \in \mathbb{R}^{42}$  consists of body angular velocity  $\omega_t \in \mathbb{R}^3$ , projected gravity vector  $\boldsymbol{g}_t \in \mathbb{R}^3$ , joint angles  $\boldsymbol{q}_t \in \mathbb{R}^{12}$ , joint velocities  $\dot{\boldsymbol{q}}_t \in \mathbb{R}^{12}$ , and the previous action  $\boldsymbol{a}_{t-1} \in \mathbb{R}^{12}$ , all collected from onboard sensors. The Mass-Contact Predictor Network outputs  $\hat{\boldsymbol{m}}_t \in \mathbb{R}^4$  representing the predicted mass distribution across base, hip, thigh and calf,  $\hat{\boldsymbol{c}}_t \in \mathbb{R}^{13}$  indicating the collision probabilities of body components, and  $\hat{\boldsymbol{z}}_t \in \mathbb{R}^{16}$  encoding a latent representation.

The action  $\pmb{a}_t \in \mathbb{R}^{12}$  represents the desired increment of the joint angle w.r.t the initial pose  $\hat{\pmb{q}}$ , i.e.  $\pmb{q}_t^* = \hat{\pmb{q}} + \pmb{a}_t$ . The final desired angle  $\pmb{q}_t^*$  is tracked by the torque generated by the joint-level PD controller of the joint-level actuation module in the simulator, i.e.  $\pmb{\tau} = \pmb{k}_p \cdot (\pmb{q}_t^* - \pmb{q}_t) + \pmb{k}_d \cdot (-\dot{\pmb{q}}_t)$ .

2) Critic network: The critic network  $V_{\psi}(s_t)$ , parameterized by  $\psi$ , estimates the state value function by taking privileged observation  $s_t$  as input, which is defined as:

$$
\mathbf {s} _ {t} = \left[ \begin{array}{l l l l l l l l} \mathbf {o} _ {t} & \mathbf {h} _ {t} & \mathbf {m} _ {t} & k _ {\mathrm {P D}} & \boldsymbol {p} _ {\text {c o m}} & \boldsymbol {c} _ {t} & \boldsymbol {c} _ {\boldsymbol {f}} & \boldsymbol {\mu} \end{array} \right] ^ {T} \tag {2}
$$

where  $\pmb{o}_t \in \mathbb{R}^{42}$  denotes proprioceptive observation,  $h_t \in \mathbb{R}^{187}$  represents the height map scan dots,  $m_t \in \mathbb{R}^4$  contains the masses of the base, hip, thigh, and calf,  $k_{\mathrm{PD}} \in \mathbb{R}^{24}$  stores the Proportional-Derivative (PD) control gains,  $p_{\mathrm{com}} \in \mathbb{R}^2$  represents the center of body mass,  $c_t \in \mathbb{R}^{13}$  indicates contact states of each component,  $c_f \in \mathbb{R}^4$  denotes contact forces of each foot, and  $\mu \in \mathbb{R}^1$  is the friction coefficient.

# B. Mass-Contact Predictor Network

Beyond privileged information, explicit terrain perception is crucial for legged locomotion. While conventional controllers rely on dedicated sensors like cameras [6] or LiDAR [27], Cheng et al. [28] utilized the possibility of inferring terrain information through contact interactions. Additionally, Luo et al. [3] demonstrated that real-time mass distribution estimation can enhance controller adaptability across robots with different

morphologies. Inspired by these works, we propose a Mass-Contact Predictor Network (MCP) which leverages proprioceptive information to understand the surrounding terrain while simultaneously estimating the mass distribution across different robot components.

1) Predictor Network: The MCP consists of an Encoder and a Decoder. The Encoder  $E_{\phi}(o_{t}^{H})$ , parameterized by  $\phi$ , processes  $H$  consecutive observation frames to estimate the robot's mass distribution, the contact probabilities of its body components, and to extract temporal features:

$$
\left[ \begin{array}{l l l} \hat {\boldsymbol {m}} _ {t} & \hat {\boldsymbol {c}} _ {t} & \hat {\boldsymbol {z}} _ {t} \end{array} \right] ^ {T} = E _ {\phi} \left(\boldsymbol {o} _ {t} ^ {H}\right) \tag {3}
$$

where  $\pmb{o}_t^H = \left[\pmb{o}_{t - H + 1}\dots \pmb{o}_{t - 1}\quad \pmb{o}_t\right]^T$  is a temporal observation sequence with  $H = 5$  frames in this task. The Decoder  $D_{\theta}$  utilizes the compressed representations from the encoder to predict the subsequent observation. Specifically, it uses the estimated masses  $\hat{m}_t$ , estimated collision probabilities  $\hat{c}_t$ , and the latent vector  $\hat{z}_t$  to generate the predicted next frame observation  $\hat{o}_{t + 1}$ :

$$
\hat {\boldsymbol {o}} _ {t + 1} = D _ {\theta} \left(\hat {\boldsymbol {m}} _ {t}, \hat {\boldsymbol {c}} _ {t}, \hat {\boldsymbol {z}} _ {t}\right) \tag {4}
$$

Here,  $\hat{\pmb{o}}_{t + 1}\in \mathbb{R}^{42}$  is the predicted observation at time  $t + 1$  and  $\pmb {o}_{t + 1}\in \mathbb{R}^{42}$  represents the ground truth observation.

2) Loss Function: The training objective comprises multiple loss terms that ensure the accuracy of the estimations and the meaningfulness of the latent representations. The total loss  $\mathcal{L}_{\varphi}$  is partitioned into Estimation Loss and Variational Autoencoder (VAE) Loss.

$$
\mathcal {L} _ {\varphi} = \mathcal {L} _ {\varphi} ^ {e s t} + \mathcal {L} _ {\varphi} ^ {V A E} \tag {5}
$$

The Estimation Loss  $\mathcal{L}_{\varphi}^{est}$  includes mass estimation loss and collision estimation loss. A regression loss minimizes the discrepancy between the estimated masses and the ground truth. A Binary Cross-Entropy (BCE) loss reduces the difference between the actual contact information and the estimated collision state:

$$
\begin{array}{l} \mathcal {L} _ {\varphi} ^ {e s t} = \lambda_ {m} \operatorname {M S E} (\hat {\boldsymbol {m}} _ {t}, \boldsymbol {m}) \tag {6} \\ + \lambda_ {c} \left(\boldsymbol {c} _ {t} \log \hat {\boldsymbol {c}} _ {t} + (1 - \boldsymbol {c} _ {t}) \log (1 - \hat {\boldsymbol {c}} _ {t})\right) \\ \end{array}
$$

where  $\lambda_{m}$  and  $\lambda_{c}$  are hyperparameters that balance the contributions of the respective loss terms.

The VAE framework introduces two additional loss terms: Reconstruction Loss, which measures the accuracy of the predicted observations, and Kullback-Leibler (KL) Divergence Loss, which regularizes the latent space distribution to follow a standard normal distribution.

$$
\begin{array}{l} \mathcal {L} _ {\mathrm {V A E}} = \lambda_ {\mathrm {r e c}} \operatorname {M S E} \left(\hat {\mathbf {o}} _ {t + 1}, \mathbf {o} _ {t + 1}\right) \\ + \lambda_ {\mathrm {K L}} D _ {\mathrm {K L}} \left(q \left(\mathbf {z} _ {t} \mid \mathbf {o} _ {t} ^ {H}\right) \| p \left(\mathbf {z} _ {t}\right)\right) \tag {7} \\ \end{array}
$$

where  $q(\mathbf{z}_t|\mathbf{o}_t^H)$  represents the posterior distribution of  $\mathbf{z}_t$  given  $\mathbf{o}_t^H$ , and  $p(\mathbf{z}_t)$  is the prior distribution, parameterized by a Gaussian distribution. A standard normal distribution is used for the prior distribution, and all observations are normalized to have zero mean and unit variance.  $\lambda_{\mathrm{rec}}$  and  $\lambda_{\mathrm{KL}}$  are hyperparameters that balance the respective loss terms.

# C. Reward Function Design

The reward functions are designed to encourage robots to learn to stand in extremely complex terrain while maintaining safety, which are structured into four main categories as shown in Table I. Next, the impact of each category on fall recovery will be discussed in detail.

![](images/22db66c2724d6c6a92dac734e497bd01922835fd8775c2a749e4cb78075458b1.jpg)  
Fig. 3: Upright Orientation Reward function and corresponding robot pose. The reward is computed as  $\exp \left(-\frac{(g_z + 1)^2}{2\sigma^2}\right)$ , reaching its maximum at the upright position ( $g_{z} \approx -0.98$ ).

1) Orientation Posture: This category integrates multiple orientation-related rewards to maintain a stable posture and guide upright recovery behavior. The base orientation component  $(g_{xy}^2)$  promotes stable body posture by penalizing excessive tilt from the horizontal plane, which is crucial for maintaining balance during the recovery process. The upright orientation reward, implemented through a Gaussian-based function  $\exp \left(-\frac{(g_z + 1)^2}{2\sigma^2}\right)$ , facilitates recovery behavior by creating a gradient that approaches zero when the robot's ventral surface faces upward ( $g_z \approx 0.98$ ), and reaches maximum when the robot is upright ( $g_z \approx -0.98$ ), as shown by the blue curve in Fig. 3. Additionally, when the robot achieves near-upright orientation (defined by threshold  $\epsilon$ ), a postural convergence term  $\exp \left(-|q - q_{stand}|^2\right)$  encourages convergence to a predetermined reference posture. These components are combined with appropriate weights:

$$
\begin{array}{l} R _ {\text {o r i e n t a t i o n}} = \omega_ {1} \boldsymbol {g} _ {x y} ^ {2} + \omega_ {2} \exp \left(- \frac {(g _ {z} + 1) ^ {2}}{2 \epsilon^ {2}}\right) \tag {8} \\ + \omega_ {3} \exp \left(- \left(\boldsymbol {q} - \boldsymbol {q} _ {\text {s t a n d}}\right) ^ {2}\right) \cdot \mathbb {1} \left\{\left| g _ {z} + 1 \right| <   \epsilon \right\} \\ \end{array}
$$

where  $\omega_{1},\omega_{2}$ , and  $\omega_{3}$  are weighting coefficients that balance the influence of each component in the overall orientation control strategy.

2) Contact Management: The contact management component focuses on maintaining appropriate contact states between the robot and the environment through two key mechanisms. The feet contact term  $\sum_{i=1}^{4} \mathbb{1}_{\text{contact}_i}$  introduces a discrete reward that sums the binary ground contact indicators across all four feet, promoting stable recovery through appropriate foot placement. The body contact term  $\mathbb{1}_{\text{contact}}$  discourages any undesired contact between the robot's body (excluding feet) and the environment, helping prevent potentially dangerous collisions or unstable configurations. These components are combined as:

$$
R _ {\text {c o n t a c t}} = \omega_ {4} \cdot \sum_ {i = 1} ^ {4} \mathbb {1} _ {\text {c o n t a c t} _ {i}} + \omega_ {5} \cdot \mathbb {1} _ {\text {c o n t a c t}} \tag {9}
$$

where  $\omega_{4}$  and  $\omega_{5}$  are weighting factors that balance the importance of maintaining proper foot contact while avoiding unwanted body contact.

3) Stability Reward: The stability control terms ensure safe and controlled recovery behavior through force regulation and position maintenance. Similar to stability mechanisms in [22], we incorporate terms to promote recovery on complex terrains. The safety force regulation term  $\sum_{i=1}^{4}||\pmb{f}_i^{xy}||_2$  penalizes horizontal forces at knee contacts, where  $\pmb{f}_i^{xy}$  represents the horizontal components of contact forces at the  $i$ -th knee joint. This helps improve recovery behavior on stairs and slopes, where horizontal forces against vertical surfaces can generate adverse rolling moments. The body position bias is implemented through a clipped Euclidean distance reward:

$$
\begin{array}{l} R _ {\text {s t a b i l i t y}} = \omega_ {6} \cdot \sum_ {i = 1} ^ {4} \left\| f _ {i} ^ {x y} \right\| _ {2} \tag {10} \\ + \omega_ {7} \cdot \mathrm {c l i p} (| | \pmb {p} _ {c u r r e n t} ^ {x y} - \pmb {p} _ {i n i t} ^ {x y} | | _ {2}, 0, 4) \\ \end{array}
$$

where  $p_{\text{current}}^{xy}$  and  $p_{\text{init}}^{xy}$  represent the current and initial horizontal positions of the robot's main body, and  $\omega_6$ ,  $\omega_7$  are the corresponding weights. The force regulation prevents unsafe interactions with the environment, while the body-bias penalty mechanism discourages undesired displacement during recovery attempts. Unlike [22], our method explicitly considers additional constraints to adapt to steeper stairs and discontinuous gaps, ensuring recovery behavior remains consistent under extreme conditions.

![](images/de5d4afb633ba925f28ecde024273bdb1396aeee6baadfd17cc0750c0a2c3647.jpg)  
Fig. 4: Unstable vertical contact case: Elbow contact with vertical surfaces generates high  $f_{xy}$  forces, causing significant pitch instability and upward CoM trajectory that can lead to falling from elevated platforms.

![](images/19800f67026b90d2d874f4ab85c391bfe43b5833a1985da894d3200982817cf3.jpg)  
Fig. 5: Stable horizontal contact case: Elbow contact with horizontal surfaces produces primarily  $f_{z}$  forces, enabling controlled sideways rolling with stable CoM trajectory and minimal positional displacement.

As illustrated in Equation 10, the  $f_{xy}$  penalty component of  $R_{\mathrm{stability}}$  directly addresses critical stability challenges during

recovery. When the robot's elbow contacts a vertical surface (Fig. 4), the resulting horizontal force causes the center of mass to rise upward while inducing significant pitch variation. This creates unstable dynamics that can lead to dangerous rolling, particularly on steep terrain. In contrast, contact with horizontal surfaces (Fig. 5) enables the robot to maintain a relatively stable center of mass trajectory while executing controlled sideways rolling motions that facilitate safer recovery.

By penalizing high horizontal contact forces against vertical surfaces, our stability control reward guides the policy to 1) modulate joint torques when exploring contact points, 2) prefer contact configurations that maintain COM stability, and 3) reduce excessive pitch variations that lead to uncontrolled tumbling to some extent.

4) Motion Constraints: This component implements standard kinematic constraints on the robot's limb positions, velocities, and accelerations to ensure smooth and stable motion execution. These basic constraints follow conventional robotics practice and help prevent excessive joint movements during recovery.

TABLE I: Reward terms for quadrupedal recovery  

<table><tr><td>Category</td><td>Reward</td><td>Equation</td><td>Weight (wi)</td></tr><tr><td rowspan="3">Orientation Posture</td><td>Base Orientation</td><td>g2xy</td><td>-0.5</td></tr><tr><td>Upright Orientation</td><td>exp(-((gz+1)2/2ε2))</td><td>6.0</td></tr><tr><td>Target Posture</td><td>exp(-(q-qstand)2) if |gz+1|&lt;ε</td><td>4.0</td></tr><tr><td rowspan="2">Contact Management</td><td>Feet Contact</td><td>∑i=141fcontacti</td><td>0.3</td></tr><tr><td>Body Contact</td><td>1contact</td><td>-0.2</td></tr><tr><td rowspan="2">Stability Control</td><td>Safety Force</td><td>∑i=14||fixy||2</td><td>-1.0e-2</td></tr><tr><td>Body-bias</td><td>clip(||pxcurrent - pxyinit||2, 0, 4)</td><td>-0.1</td></tr><tr><td rowspan="6">Motion Constraints</td><td>Position Limits</td><td>∑i=11qiq&gt;qmax||qi&lt;qmin</td><td>-1.0</td></tr><tr><td>Angular Velocity Limit</td><td>max(|q|-0.8, 0)</td><td>-0.1</td></tr><tr><td>Joint Acceleration</td><td>q2</td><td>-2.5e-6</td></tr><tr><td>Joint Velocity</td><td>q2</td><td>-1.0e-2</td></tr><tr><td>Action Smoothing</td><td>(a_t - a_{t-1})^2</td><td>-0.01</td></tr><tr><td>Joint Torques</td><td>τ2</td><td>-5.0e-4</td></tr></table>

The Orientation and Posture terms guide upright recovery with significant weights on upright orientation and target posture. Contact Management promotes proper foot placement while penalizing undesired body contacts. Stability Control introduces crucial safety measures by regulating contact forces and limiting positional drift. Motion constraints terms maintain motion feasibility through position limits, velocity constraints, and various smoothing penalties. This comprehensive design enables stable and efficient recovery strategies while ensuring smooth and natural movements across challenging scenarios.

# D. Curriculum Learning

We adopted curriculum learning [29] to facilitate progressive learning of recovery abilities across challenging terrains. Each terrain type incorporates randomization in obstacle placement, sizes, and gaps to improve robustness and prevent overfitting. The difficulty of each terrain can be continuously adjusted by modifying parameters such as obstacle density, height variations, and gap sizes, as shown in Fig. 6.

![](images/ba7985f817ef7bf6e2896ba5c25267d6a3f576a740c28ca81ced608b727681ff.jpg)  
Fig. 6: Terrains with 10 different levels.

# IV. EXPERIMENTS

# A. Implementation details

1) Training: Our controller is trained in NVIDIA Isaac Gym [30], leveraging its capability for efficient parallel simulations. We train the policy by PPO [31] with 4,096 parallel domain-randomized morphology quadrupedal robots. Episodes begin with a random supine position and terminate after 350 timesteps. The networks are optimized by the Adam [32]. All the methods above are trained using curriculum learning and reward functions detailed by Fig. 6 and table I.

Training is conducted on a workstation with an Intel Core i7-13700K CPU, 32 GB RAM, and an NVIDIA RTX 4070 Ti GPU. To enhance policy robustness, we implement domain randomization as shown in Table II.

TABLE II: Domain randomization ranges applied in simulation.  

<table><tr><td>Type</td><td>Parameters</td><td>Range</td><td>Units</td><td>Parameters</td><td>Range</td><td>Units</td></tr><tr><td rowspan="7">Morphology</td><td>Trunk Mass</td><td>[4.00, 28.00]</td><td>kg</td><td>Trunk Length</td><td>[0.37, 0.65]</td><td>m</td></tr><tr><td>Trunk Width</td><td>[0.09, 0.30]</td><td>m</td><td>Trunk Height</td><td>[0.11, 0.19]</td><td>m</td></tr><tr><td>Hip Mass</td><td>[0.30, 0.69]</td><td>kg</td><td>Hip Length</td><td>[0.03, 0.05]</td><td>m</td></tr><tr><td>Thigh Mass</td><td>[0.60, 4.00]</td><td>kg</td><td>Thigh Length</td><td>[0.21, 0.35]</td><td>m</td></tr><tr><td>Thigh Width</td><td>[0.02, 0.04]</td><td>m</td><td>Thigh Height</td><td>[0.03, 0.05]</td><td>m</td></tr><tr><td>Calf Mass</td><td>[0.10, 0.86]</td><td>kg</td><td>Calf Length</td><td>[0.21, 0.35]</td><td>m</td></tr><tr><td>Calf Width</td><td>[0.016, 0.020]</td><td>m</td><td>Calf Height</td><td>[0.013, 0.019]</td><td>m</td></tr><tr><td rowspan="3">Control</td><td>Kp factor</td><td>[20, 80]</td><td>N·m/rad</td><td>Kd factor</td><td>[0.6, 2.0]</td><td>N·m·s/rad</td></tr><tr><td>Motor strength</td><td>[0.9, 1.1]</td><td>N·m</td><td>COM shift</td><td>[-0.05, 0.05]</td><td>m</td></tr><tr><td>Payload</td><td>[-2.0, 2.0]</td><td>kg</td><td>Motor Friction</td><td>[0.2, 1.25]</td><td>N·m</td></tr></table>

2) Deploying: To demonstrate our method's recovery capacity over challenging terrains and robustness in extremely high-risk obstacles, we implement our method on the Unittree Go2 robot. The control policy is deployed on the robot's onboard NVIDIA Jetson Orin Nano. Our controller operates at  $50\mathrm{Hz}$ , receiving joint states and IMU data as input. The deployment process requires minimal adaptation, primarily involving sensor data preprocessing and action scaling to match the hardware specifications.

# B. Compared Methods

We compare our methods with serval baselines and ablations as follows.

- FR-Net (Ours): Training with all modules.  
- FR-Net w/o Mass: Training without mass distribution estimation.  
- FR-Net w/o Col: Training without collision estimator.  
- FR-Net w/o Est: Training without Auto-encoder model.

![](images/ce4a551078d2b14064d7d10908498be076d3cdc75b29d7841bfe3b6a5849a32c.jpg)  
Fig. 7: Evaluating the impact of different algorithms on different challenging terrains.

- DreamRiser [14]: The policy is trained concurrently with an autoencoder estimating the body velocity and a context vector, without the morphology knowledge.  
- RMA [33]: An online adaptation approach with a teacher-student framework that enables rapid terrain adaptation through extrinsics prediction.  
- Vanilla PPO [31]: Training with only proprioception.

For ablation studies, we fix the random seed to ensure consistent initialization, isolating the impact of different methods. To ensure statistical reliability during final evaluations, we test each method with four random seeds and report the mean success rate alongside the standard deviation.

# C. Analysis of the Success Rate

We assess policy robustness across ten difficulty levels, with increasing complexity in environmental parameters. Each level deploys 2048 robots with diverse morphologies (e.g., Go2, Lite3, Spot, Aliengo, and Go1). Success is defined as achieving a stable upright pose within five seconds, with position displacement under 1 meter. While all methods perform well at lower difficulty levels, performance gaps widen significantly as complexity increases.

Figure 7 illustrates FR-Net's superior performance across varying terrains. While all algorithms achieve high success rates ( $>90\%$ ) at low difficulty levels (1-3), performance differences become evident as difficulty increases. At maximum difficulty, FR-Net attains the highest success rates on Rough Terrains (69.5%) and Beams (64.1%), surpassing Vanilla PPO by  $21.8\%$  and  $25.3\%$ , respectively. On Stairs and Slopes, FR-Net achieves  $\geq 58\%$  success at level 10, while alternatives fall below  $45\%$ . In more demanding terrains (Discrete Stones, Gaps, and Beams), FR-Net outperforms DreamRiser by  $8 - 12\%$  and Vanilla PPO by  $13 - 25\%$ . Ablation studies further show FR-Net's robustness: removing state estimation reduces Beam performance by  $12.7\%$ , and omitting mass consideration lowers Gaps success from  $46.8\%$  to  $35.5\%$ . These results confirm FR-Net's ability to navigate complex environments effectively.

# D. Effects of Stability Reward

We further investigate the effectiveness of our proposed reward functions with stability control reward. As shown in Fig. 8, the FR-Net with these rewards demonstrates remarkable performance on challenging terrains. On  $40^{\circ}$  stairs, the robot maintains lateral displacement within  $0.8\mathrm{m}$ , while on  $40^{\circ}$

slopes, it limits displacement to  $1.2\mathrm{m}$ . This controlled recovery behavior effectively prevents dangerous tumbling on steep terrains, significantly enhancing safety during recovery maneuvers. The comparison clearly illustrates that without these rewards, the robot exhibits unstable behaviors and dangerous rolling motions, particularly evident in the bottom sequences of both stairs and slope scenarios.

![](images/5c868cc947ca9b20ecf4b2297ec8ee0d82974c24168c4e8e4d463eb1faa583ea.jpg)

![](images/ece84f3bc1f3bd45ec54181b6be9ff2004d32b4232a351f77c0b17964f11f930.jpg)

![](images/144196c5b45da8c716b812af54e29d6a0343d20cd17efc31fb6febb91b414bb1.jpg)

![](images/b93af84f40979cf9406feab0f6d62b56ff70e9b9f949ea355644eaa026c09a35.jpg)  
Fig. 8: Our methods demonstrate exceptional performance on tilted stairs and slopes. All dogs are positioned in a supine posture on a  $40^{\circ}$  incline.

# E. Real-World Experiments

We extensively validate our approach through real-world experiments using the Unitree Go2 quadrupedal robot across eleven diverse challenging scenarios, as shown in Fig. 1. The testing environments range from natural terrains like grass fields and small stones to structured obstacles including stairs, air beams, and hazardous gaps. Our method demonstrates robust recovery capabilities across all scenarios, successfully bridging the reality gap from simulation to real-world deployment. To mitigate aggressive motions learned through RL, scaling actions by a decay factor and adjusting PD parameters (higher derivative gain  $k_{d}$ , lower proportional gain  $k_{p}$ ) may help generate smooth motions during deployment.

![](images/9ac928854b983d8bfea8dd0745e68183a1c526072f0d37fd56cf6765471aa991.jpg)  
Fig. 9: Comparative recovery sequences on  $38.5^{\circ}$  stairs with and without stability control reward. Bottom: corresponding position shift timeline.

Particularly noteworthy performances are observed in three highly challenging scenarios. Fig. 9 presents a detailed comparison of recovery behaviors on stairs. The top sequence shows our method with the Stability Control reward, demonstrating controlled recovery that prevents downward tumbling. In contrast, the bottom sequence shows the baseline method without this reward, resulting in dangerous rolling motions down the stairs. This comparison clearly validates the effectiveness of our reward design in maintaining safer recovery behaviors on hazardous terrains.

![](images/36ddda189e2a80a71d0996e825b8a1c2ddb73644822a8c60c9629baa7b37e202.jpg)  
Fig. 10: Recovery sequence on challenging gaps (t = 0.00 s to 2.30 s) with corresponding joint torque profiles.

We further evaluate our method's robustness on challenging gaps, as shown in Fig. 10. The sequential snapshots demonstrate the robot's recovery capability when encountering hazardous situations. At  $t = 1.40$  s, two legs step into the gap. While our method cannot precisely predict contact geometry in these complex scenarios with hidden surfaces, the robot still manages to execute effective recovery motions ( $t = 1.40$  s to 2.30 s) based on the available proprioceptive feedback. Through a combination of contact detection and reactive adaptation, the robot adjusts its limb positioning to leverage the detected support surfaces.

We evaluate our method on suspended beams, as shown in Fig. 11. From an initial unstable position  $(\mathrm{t} = 0.00\mathrm{s})$ , the robot executes a controlled recovery despite the challenging confined environment. The contact visualization reveals that only three legs engage with the ground, with the rear left foot

![](images/861d5955b6e94e4c836eaed7812f3d2aad1650abdcdbf0e7a105fc526421960a.jpg)  
Fig. 11: Recovery sequence on suspended beams (t = 0.00 s to 1.50 s) with corresponding foot contact states.

intentionally maintained off-ground. During the critical phase  $(t = 0.40 - 1.00\mathrm{s})$ , our approach coordinates precise weight redistribution among supporting legs, particularly using the front right leg for stabilization. This strategic planning prevents mechanical wedging between beams and achieves a stable final pose  $(t = 1.50\mathrm{s})$ . The successful recovery with partial support demonstrates our method's capabilities in confined scenarios.

![](images/f99a7c9ea37ee097b5fbb341a497b3a09fe2866c3110de2f3cda8280da89d05b.jpg)  
Fig. 12: Analysis of MCP output. Top: Sequential snapshots showing recovery transition from  $8.00\mathrm{s}$  to  $9.05\mathrm{s}$ . Bottom Left: Heat map of mass prediction error between estimated and actual values across body components. Bottom Right: Contact probability heat map showing predicted collision likelihood for different leg segments during recovery.

Fig. 12 demonstrates our Mass-Contact Predictor's performance during robot recovery. In the static phase (before 8.25 s), mass estimation accuracy is limited due to minimal joint forces, visible as blue regions in the bottom left heat map. During dynamic motion (8.25-9.05 s), prediction accuracy improves significantly with increased joint loads. Note that *4 represents the sum of four joints. The normalized scale is 15 for the body and 5 for the limbs. The bottom right visualization shows contact probability predictions, demonstrating how our approach anticipates physical interactions during recovery without external sensing.

# F. Validation on Humanoid Robot

We test our framework on the humanoid robot Unitree G1 in simulation, as shown in Fig. 13, using our proposed reward functions together with the ones that are specific for humanoid robots [34], [35]. Detailed reward designs can be found in the supplementary material available at [36]. The robot successfully recovers on irregular terrains, demonstrating the adaptability of our methods.

# V. CONCLUSION AND LIMITATIONS

We proposed FR-Net, a robust framework for quadrupedal fall recovery in challenging terrains. By integrating a Mass

![](images/9851fb4679a674ddd2ba64f509e89aabf413ffa104c5fd49a5202dfd3989937d.jpg)  
Fig. 13: Recovery motions of the humanoid robot Unitree G1 in simulation.

Contact Predictor and carefully designing reward functions, FR-Net achieved safe, efficient, and generalizable recovery motions. Extensive experiments demonstrated its superior performance in complex environments, with effective real-world deployment on the Go2 robot. This work demonstrates the potential of learning-based approaches for enhancing legged robot autonomy and adaptability.

Despite these achievements, our approach currently estimates only body and joint collisions rather than precise contact locations on the robot's surface, particularly in scenarios like gaps where the system detects general collision states but not exact terrain geometry. Integration of additional tactile sensors could address this limitation in future work.

# REFERENCES

[1] A. Abdalla, M. Focchi, R. Orsolino, and C. Semini, "An efficient paradigm for feasibility guarantees in legged locomotion," IEEE Transactions on Robotics, vol. 39, no. 5, pp. 3499-3515, 2023.  
[2] C. Zhang, N. Rudin, D. Hoeller, and M. Hutter, "Learning agile locomotion on risky terrains," in 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2024, pp. 11864-11871.  
[3] Z. Luo, Y. Dong, X. Li, R. Huang, Z. Shu, E. Xiao, and P. Lu, "Moral: Learning morphologically adaptive locomotion controller for quadrupedal robots on challenging terrains," IEEE Robotics and Automation Letters, 2024.  
[4] X. Cheng, K. Shi, A. Agarwal, and D. Pathak, "Extreme parkour with legged robots," in 2024 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2024, pp. 11443-11450.  
[5] D. Hoeller, N. Rudin, D. Sako, and M. Hutter, "Anymal parkour: Learning agile navigation for quadrupedal robots," Science Robotics, vol. 9, no. 88, p. eadi7566, 2024.  
[6] S. Luo, S. Li, R. Yu, Z. Wang, J. Wu, and Q. Zhu, "Pie: Parkour with implicit-explicit learning framework for legged robots," IEEE Robotics and Automation Letters, 2024.  
[7] J. Hwangbo, J. Lee, A. Dosovitskiy, D. Bellicoso, V. Tsounis, V. Koltun, and M. Hutter, "Learning agile and dynamic motor skills for legged robots," Science Robotics, vol. 4, no. 26, p. eauu5872, 2019.  
[8] P. Arm, G. Waibel, J. Preisig, T. Tuna, R. Zhou, V. Bickel, G. Ligeza, T. Miki, F. Kehl, H. Kolvenbach et al., "Scientific exploration of challenging planetary analog environments with a team of legged robots," Science robotics, vol. 8, no. 80, p. eade9548, 2023.  
[9] F. Jenelten, J. He, F. Farshidian, and M. Hutter, “Dtc: Deep tracking control,” Science Robotics, vol. 9, no. 86, p. eadh5401, 2024.  
[10] M. Khorram and S. A. A. Moosavian, “Balance recovery of a quadruped robot,” in 2015 3rd RSI International Conference on Robotics and Mechatronics (ICROM). IEEE, 2015, pp. 259–264.  
[11] M. Focchi, V. Barasuol, M. Frigerio, D. G. Caldwell, and C. Semini, "Slip detection and recovery for quadruped robots," Robotics Research: Volume 2, vol. 3, pp. 185-199, 2017.  
[12] J. Lee, J. Hwangbo, and M. Hutter, "Robust recovery controller for a quadrupedal robot using deep reinforcement learning," arXiv preprint arXiv:1901.07517, 2019.  
[13] G. Zhang, H. Liu, Z. Qin, G. V. Moiseev, and J. Huo, “Research on self-recovery control algorithm of quadruped robot fall based on reinforcement learning,” in Actuators, vol. 12, no. 3. MDPI, 2023, p. 110.

[14] I. Nahrendra, M. Oh, B. Yu, H. Lim, and H. Myung, "Robust recovery motion control for quadrupedal robots via learned terrain imagination," arXiv preprint arXiv:2306.12712, 2023.  
[15] T. Yang, W. Zhang, Z. Yu, L. Meng, C. Fu, and Q. Huang, "Falling prediction and recovery control for a humanoid robot," in 2018 IEEE-RAS 18th International Conference on Humanoid Robots (Humanoids). IEEE, 2018, pp. 1073-1079.  
[16] S. Li, Y. Pang, P. Bai, S. Hu, L. Wang, and G. Wang, "Dynamic fall recovery control for legged robots via reinforcement learning," Biomimetics, vol. 9, no. 4, p. 193, 2024.  
[17] C. Yang, C. Pu, G. Xin, J. Zhang, and Z. Li, “Learning complex motor skills for legged robot fall recovery,” IEEE Robotics and Automation Letters, vol. 8, no. 7, pp. 4307–4314, 2023.  
[18] C. Gaspard, M. Duclusaud, G. Passault, M. Daniel, and O. Ly, “Frasa: An end-to-end reinforcement learning agent for fall recovery and stand up of humanoid robots,” arXiv preprint arXiv:2410.08655, 2024.  
[19] L. Smith, J. C. Kew, X. B. Peng, S. Ha, J. Tan, and S. Levine, "Legged robots that keep on learning: Fine-tuning locomotion policies in the real world," in 2022 International Conference on Robotics and Automation (ICRA). IEEE, 2022, pp. 1593-1599.  
[20] Y. Ji, G. B. Margolis, and P. Agrawal, "Dribblebot: Dynamic legged manipulation in the wild," in 2023 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2023, pp. 5155-5162.  
[21] Y. Ma, F. Farshidian, and M. Hutter, "Learning arm-assisted fall damage reduction and recovery for legged mobile manipulators," in 2023 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2023, pp. 12-149-12-155.  
[22] R. Scalise, E. Caglar, B. Boots, and C. C. Kessens, "Toward Self-Righting and Recovery in the Wild: Challenges and Benchmarks," in 2024 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2024, pp. 15329-15335.  
[23] T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning robust perceptive locomotion for quadrupedal robots in the wild," Science robotics, vol. 7, no. 62, p. eabk2822, 2022.  
[24] G. B. Margolis, G. Yang, K. Paigwar, T. Chen, and P. Agrawal, “Rapid locomotion via reinforcement learning,” The International Journal of Robotics Research, vol. 43, no. 4, pp. 572–587, 2024.  
[25] Z. Fu, A. Kumar, A. Agarwal, H. Qi, J. Malik, and D. Pathak, "Coupling vision and proprioception for navigation of legged robots," in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022, pp. 17 273-17 283.  
[26] M. T. Span, "Partially observable markov decision processes," in Reinforcement learning: State-of-the-art. Springer, 2012, pp. 387-414.  
[27] D. Wisth, M. Camurri, and M. Fallon, “Vilens: Visual, inertial, lidar, and leg odometry for all-terrain legged robots,” IEEE Transactions on Robotics, vol. 39, no. 1, pp. 309–326, 2022.  
[28] Y. Cheng, H. Liu, G. Pan, H. Liu, and L. Ye, "Quadruped robot traversing 3D complex environments with limited perception," in 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2024, pp. 9074-9081.  
[29] X. Wang, Y. Chen, and W. Zhu, “A survey on curriculum learning,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 44, no. 9, pp. 4555–4576, 2021.  
[30] V. Makoviychuk and et al., "Isaac gym: High performancegpu-based physics simulation for robot learning," in Proceedings of the 35th Conference on Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track (Round 2), 2021.  
[31] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.  
[32] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in Proc. 3rd Int. Conf. on Learn. Representations (ICLR), 2014, arXiv:1412.6980.  
[33] A. Kumar, Z. Fu, D. Pathak, and J. Malik, "RMA: Rapid Motor Adaptation for Legged Robots," in Proceedings of Robotics: Science and Systems (RSS), vol. XVII, 2021, p. 011.  
[34] X. He, R. Dong, Z. Chen, and S. Gupta, "Learning getting-up policies for real-world humanoid robots," Robot. Sci. Syst., 2025, arXiv:2502.12152.  
[35] T. Huang, “Learning humanoid standing-up control across diverse postures,” Robot. Sci. Syst., 2025, arXiv:2502.08378.  
[36] "Supplementary Material for Reward Designs," https://anonymous.4open.science/r/Recovery_Rebuttal_Appendix-513D/README.md, 2025, accessed: May 7, 2025.