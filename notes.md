# [GNN Open course](https://gnn.seas.upenn.edu/lectures/lecture-1/)

## Lecture 1
### 1.1 Graph Neural Networks
Objectives:
1. develop the ability to use GNNs in practical applications.
2. Understand the fundamental properties of GNNs
3. Identify situations where GNNs have potential 
4. Formulate problems with GNNs.
5. Develop solutions. 

1. Why? -> they are pervasive models of structure
2. How? -> using a neural network -> Fully connected neural networks do not scale. -> Convolutions (in time or graphs) are the key to scalable machine learning.
3. Convolutional filters in Euclidean space and convolutional filters on graphs.
4. Convolutional neural networks and Graph neural networks. 

### 1.2 Machine Learning on Graphs: The Why
- Graphs are generic models of signal structure that can help to learn in several practical problems.

Example: Authorship Attribution with Word Adjacency Networks (WANs)
**Nodes** represent different function words. 
**Edges** how often words appear close to each other. 
- WAN differences differentiate the writing styles of Marlow and Shakespeare

Reccommendation System with Collaborative Filtering
**Nodes** represent different customers 
**Edges** are their average similarity in product ratings
-> the graph informs the completion of ratings when some are unknown and are to be predicted 

- Graphs are more than data structures -> they are models of physical systems with multiple agents. 
- the graph is the source of the problem -> challenge is that goals are global but information is local. 

### 1.3 Machine Learning on Graphs: The How
- There is overwhelming empirical and theoretical justification to choose a neural network (NN). 
- Challenge is that we want to run a NN over unordered data.
- Generic NNs do not scale to large dimensions -> CNNs do scale
    - CNNs are made up of layers composing convolutional filter banks with pointwise nonlinearities. 
    - generalize convolutions to graphs-> compose graph filter banks with pointwise nonlinearities.
    stack in layers to create a GNN

### 1.4 Convolutions in Time, in Space, and on Graphs
- how do we generalize convolutions in time and space to operate on graphs? 
    - convolutions are operations on graphs
- we can describe discrete time and space using graphs athat support time or space signals. 
    - line graph represents adjacency of points in time 
    - grid graph repressents adjacency of points in space
- use line and grid graphs to write convolutions as polynomials on respective adjacency matrices S. 
- use line and grid graphs to write convolutions as polynomials on respective adjacency matrices S.

-use graphs as generic dsescrriptors of signal structure with signal values associated to **nodes** and **edges** expressing expected similarity between signal components. 
- **nodes** are transceivers. Signal values are QoS requirements. **Edges** are wireless channels.
- we've already seen that convolutions in time and space are polynomials on adjacency matrices. 

### 1.5 Convolutional and Graph Neural Networks
- CNNs and GNNs are minor variations of linear convolutional filters
- A NN composes a cascade of layers, each of which are themselves compositions of linear maps with pointwise nonlinearities. 
    - does not scale well
- a CNN composes a cascade of layers, each of which are themselves compositions of convolutions with pointwise nonlinearities.
    - scales well, the deep learning workhorse
    - CNNs are minor variation of convolutional filters.
        - just add nonlinearity and compose. they scale because convolutions scale.
- Those convolutions are polynomials on the adjacency matrix of a line graph. 
    - just another way of writing convolutions and just another way of writing CNNs
    - but one that lends itself to generalization
-> this leads to an intro to GNNs
- the graph can be any arbitrary graph. 
- the polynomial on the matrix resentation S becomes a graph convolutional filter. 
- aGNN composes of a cascade of layers, each of which are themselves compositions of graph convolutions with pointwise nonlinearities. 
- a CNN can be recovered form a GNN if S describes a line graph. 
- growing evidence of scalability in GNNs
- A GNN is a minor variation of a graph filter -> just add nonlinearity and compose. 

## Lecture 2
### 2.1 Artificial Intelligence as Statistical Learning
- **AI** extracts information from observations
    - observations -> AI -> Informations
    - observations = inputs, information = outputs
    - input $x$ and output $y$, by a statistical model $p(x,y)$
- AI is not perfect. Nature and AI may produce different outputs. 
    - Nature relates $x$ and $y$ with distribution $p(x,y)$.
    - AI relates $x \exist \real^n$ and $\^{y}=\phi(x)$ with function $\phi(x)$
- **Loss function** $l(y,\^{y}) = l(y, \phi(x))$ measures cost of predicting $\^{y} =\phi(x)$ when actual input is y.
    - In estimation problems we often use quadratic loss
        - $l(y,\^{y}) = || y-\^{y}||^2_2$
        - In classification problems we often use hit loss -> $ l(y,\^{y}) = ||y - \^{y}||_0 = \neq (y \neq \^{y})$
- Average thee loss $l(y,\phi(x))$ over natures distribution $p(x,y)$ and choose best estimator/classifier.
    - $\phi^* = argmin E_{p(x,y,)}[l(y,\phi(x))]$  
    -  AI predicts $\phi(x)$. Nature draws y. Evaluate loss $l$. Take loss expectation over distribution $p(x,y)$.
        -  Optimal estimator is the function with minimum average cost over all possible estimators. 
    - This optimization program is called the statistical risk minimization (SRM) problem.
- SRM problem leads to learning or training, which is the process of solving the SRM problem.
    - Outcome of learning is fucntion $\phi^*$ with minimum average statistical loss -> We learn to estimate y -> During execution time, we just evaluate $\phi(x^*)$ to predict output associated with input x.

###  2.2 A Word on Models
- We have reduced learning to the solution of a statistical risk minimization problem -> Require access to the distribution $p(x,y)$  -> a model of how x and y are jointly generated. 
    - where is the model coming from?
        - we know the laws that relate inputs and outputs 
        - we dont understand the models
        - or we acquire data pairs $(x_q, y_q) \approx p(x,y)$ to estimate the model -> we learn the distribution.
        - or bypass the learning of the distribution -> go straight to the learning of the estimation map $\phi(x)$ 

### 2.3 Empirical Risk Minimization (ERM)
- **AI** and **ML** in this course refer to the pipeline where we learn from data sampels. Not distributions. AI learns to imitate input output pairs observed in nature.
- SRM works on the cost averaged over the distribution of inputs and outputs: 
    - $\phi^* = argminE_p(x,y)[l(y,\phi(x))]$ whew $E(x,y)$ is the expectation
    - this expectation can be approximated with data 
        - acquire training set with $Q$ pairs $(x_q,y_q) \exist T$ drawn independently from distribution $p(x,y)$
        - For suffeciently large Q we can approximate 
            - $E_p(x,y)[l(y,\phi(x))] \approx \frac{1}{Q} \sum^Q_{q=1} l(y_q, \phi(x_q))$
        - law of large numbers. true under very mild conditions. 
- Replace SRM with emperical risk minimization (ERM)
    - $ \phi_s^* = argmin E_p(x,y)[l(y,\phi(x))] \rightarrow \phi_E^* = argmin \frac{1}{Q} \sum ^Q_{q=1} l(y_q, \phi(x_q)) $
    - one would think the optima are close $\rightarrow \phi_S^* \approx \phi^*_E$ but not true. 
    - solution of ERM is trivial: $\phi(x_q)= y_q$ for all pairs in the training set.
        - nope -  uses no information about observations outside the training set. 

### 2.4 ERM with Learning Parametrizations
- a sensical ERM problem, requires the introduction of a function class $C$. 
    - we can select the class of linear functions $\phi(x) = Hx$ and solve for 
    $$
    H^* = argmin_H \frac{1}{q} \sum^Q_{q=1} l(y_q,Hx_q)
    $$
    - This choice of parametrization may be good or bad (but atleast sensical)
        - having $H^*$ allows estimates $\^{y} = H^*x$ for observations $x$ outside the training set. 
- Fundamental theorem of statistical learning : ERM is a valid approximation of SRM. Just need to identify the appropriate function class $C$. This problem is unavoidable. 
- SRM learns from del -> Parametrized ERM learns from data -> Three differences: 
    - The distribution is unknown -> We have access to a training set of data samples.
    - The non parametric ERM problem is nonsensical -> we restrict the function class $C$
    - the statistical risk -> replaced by the empirical risk. 
- Therefor we have the training set, the function class, and empirical error. 
- Here ML = AI = ERM.
- three components of ERM are a dataset, a loss function and a function class. 
- Designing an ML/AI systemmeans selecting the appropriate function class $C$. -> the function class determines generalization from inputs in training set to unseen inputs. 

### 2.5 Stochastic Gradient Descent (SGD)
- We have seen that the training of a estimator requires minimization of the empirical risk. 
- Minization of the average loss function defined as the average of pointwise loss function. It's particular form notwithstanding, just minimization -> use gradient descent algorithm. 
- Gradient $g(H) = \nabla L(H)$ is perpendicular to level set of loss $L(H)$
    - the gradient points towards the minimum -> Angle is less than $\pi/2$ -> $-g^T(H)(H-H*)>0$. 
    - We can then use gradients in a gradient descent algorithm: $H_{t+1} = H_t - \epsilon g(H_t)$
    - converges to the optimum $H*$ if the stepsize $\epsilon$ is sufficiently small. 
$$
g(H) = \nabla L(H) = \frac{1}{Q} \sum^Q_{q=1} \nabla_Hl(y_q,\phi(x_q;H))
$$
- Equipped with gradients, we write the gradient descent method as the recursion give by 
$$ H_{t+1} = H_t - \epsilon g(H_t) = H_t - \frac{\epsilon}{Q} \sum^Q_{q=1} \nabla_H l(y_q,\phi(x_q;H)) $$
- gradients are costly to compute -> an average of Q pointwise gradients.
to avoid this cost, we elect an SGD. 
- at iteration t, select a batch of $Q_t << Q $ samples $T_t$. Randomly chosen from dataset $T$.
- Define stochastic gradient as sum over batch:
$$
\^g (H_t) = \frac{1}{Q_t} \sum_{(x_q,y_q)\exists T_t} \nabla_H l(y_q, \phi(x_q;H_t))$$

- SGD = Replace gradients with stochastic gradients in gradient descent
$$ H_{t+1} = H_t - \epsilon \^{g}(H_t)$$
- This is cheaper to implement because the sum is over a smaller number of pointwise gradients. 
- SGD keeps the descent property bc the stochastic value is a gradient. IF samples are chosen indendently and with equal probability -> $E(\^{g}(H_t)) = g(H_t)$
    - is stochastic gradient point in the right direction on average, we move towards the optimum more often than not. 
    - Expected angle is accute. 

### 2.6 SGD Memorabilia
- GD converges because negative gradients point towards the optimum
- SGD converges because stochastic gradients do so on expectation in average. 
- the cost of computing the SG is much cheaper than the cost of computing gradients. 
- the difference between a method that works and a method that does not. 
- convergence means that as iteration index t grow $\rightarrow \lim_{t\rightarrow \inf} ||H_t - H* ||^2 < o(\epsilon/\sqrt{Q_t})$
    - we do not converge exactly-> we approach the optimum and hover around it 
    - size hover region is proportional to stepsize
    - size of hover region is inversely proportional to square root of batch size
- for a large batch size $Q_t$ we have $\^{g}(H_t) \approx g(H)_t$ -> not needed -> mistakes corrected in next step.

- everything so far applies for convex functions, in reality many problems involve functions that are not convex. 
    - this is the case for neural networks. 
    - a gradient may move iterates towards global minimum $H*$ or local min $H^\dagger$ depending on initial condition.
    - we may converge to local minima but we wont care -> Implicitly assume that $H^\dagger$ is optimal.
- stochastic gradient descent is not a great algorithm. its just the one we have. 
    - convergence speed and convergence itself is very sensitive to choice of parameters. 
    - requires trying different stepsizes and different batch sizes. maybe different initial conditions. 
    - small changes in any of these parameters may have large effects on convergence. 

### 2.7 The importance of selecting the right parametrizations
- AI reduces ERM and in ERM we choose parametrization. -> not an easy choice -> has to be accurate representation.
- ML does not require a model relating inputs x to outputs y , we dont need to know the matrix A. 
- but we need to know a class of functions to which the model belongs. 
    - we need to know the model relating inputs to outputs is linear.
- Model also needs to be sufficiently simple to operate with insufficient data 
    - this is where we leverage structure using convolutional architectures such as CNNs and GNNS
    