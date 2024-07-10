# Study of Methods for Calculating Pi Using Python
# Introduction
## Research Objective
The primary goal of this project was to explore various approaches to calculating the value of Pi using the Python programming language and different libraries. The focus was on algorithms based on recurrent formulas and series, their implementation with single-threaded, multi-threaded approaches, and the use of multiprocessing.

## Rationale
Although all scientifically valuable Pi calculations are performed on supercomputers and the results have more theoretical than practical value, the process of calculating the digits of Pi requires high computational performance and the application of various optimization methods, which can be useful in other fields of computation. Therefore, this research focuses on performance gains depending on the applied acceleration methods, while the calculations themselves represent a potentially infinite space for further improvements.

# Theoretical Part
Before moving on to the possible implementation options for calculations in code, let's look at the main families of algorithms for finding the value of Pi.
## Recurrent Formulas and Series
These are formulas/series whose values closely approximate/converge to the value of Pi.
### Machin's Formulas
These are generalizations of the formula derived by John Machin in 1706. The formulas have the following form:

$$
c_0\frac{\pi}{4} = \sum_{n=1}^{N} c_n \arctan \frac{a_n}{b_n}
$$

Currently, all searches for implementations of this formula are conducted automatically, and up to a certain point, formulas based on John Machin's formula were used to find previously unknown digits of Pi.

### BBP Series
In 1995, mathematicians Bailey, Borwein, and Plouffe derived a formula that allows the direct calculation of the d-th digit of Pi (using modular arithmetic and analysis of the impact of series terms on specific digits), making it unique among other algorithms. This formula gave rise to a family of algorithms known as "Spigot algorithms." The original formula, expressed as a sum of series, looks like this:

$$
\pi = \sum_{n=0}^{\infty} \frac{1}{16^n} \left( \frac{4}{8n+1} - \frac{2}{8n+4} - \frac{1}{8n+5} - \frac{1}{8n+6} \right)
$$


In 1997, programmer Bellard discovered a modification of the BBP formula that turned out to be 43% faster:

$$
\pi = \frac{1}{2^6} \sum_{n=0}^{\infty} \frac{(-1)^n}{2^{10n}} \left( -\frac{2^5}{4n+1} - \frac{1}{4n+3} + \frac{2^8}{10n+1} - \frac{2^6}{10n+3} - \frac{2^2}{10n+5} - \frac{2^2}{10n+7} + \frac{1}{10n+9} \right)
$$

### Ramanujan's Formulas
In 1914, mathematician Ramanujan presented 14 new formulas, among which the most famous is:

$$
\frac{1}{\pi} = \frac{2 \sqrt{2}}{9801} \sum_{k=0}^{\infty} \frac{(4k)! (1103 + 26390k)}{(k!)^4 396^{4k}}
$$

This formula, based on modular equations and hypergeometric functions, provide significant convergence at around 8 digits with each iteration. Much later, in 1988, the Chudnovsky brothers discovered a series of the same type:

$$
\frac{1}{\pi} = 12 \sum_{k=0}^{\infty} \frac{(-1)^k (6k)! (13591409 + 545140134k)}{(3k)! (k!)^3 (640320)^{3k + \frac{3}{2}}}
$$

# Practical Part
## System Technical Specifications
Calculations were conducted on a laptop with an Intel Core i7-12650H processor, 10 cores, 16 threads, base frequency 2.3GHz. When using MPI as the leading device in the cluster, a laptop with an Intel Core i5-4310M processor, 2 cores, 4 threads, base frequency 2.7GHz, was used.

## Formulas Used
For the implementation, I chose 2 methods:
* Bellard's Formula
* Chudnovsky's Formula

For these 3 methods, I used the following calculation approaches:
* Single-threaded
* Multi-threaded
* Multiprocessor
* Using a cluster via MPI

Calculations on a graphics processor using the cupy library were also considered, but it turned out that CUDA only supports floating-point types with a maximum precision of 16 digits (float64). The same situation applies to other libraries for calculations on a graphics processor. This is expected, as working with ultra-high precision numbers is quite specific and finds few applications since a precision of 16 digits is more than enough for the vast majority of mathematical calculations.

## Choosing a Library for Ultra-High Precision Numbers
The standard float type in Python supports precision up to 17 digits. Since the aim of the research is to find a much larger number of Pi digits after the decimal point, it was necessary to choose a library that implements classes allowing storage and manipulation of numbers with much greater precision. Two options were considered:
* The standard **`Decimal`** module, which can be configured to work with arbitrary precision numbers
* The **`mpmath`** library, specifically designed for high-precision mathematical calculations
Both libraries showed different results when applying different algorithms, so both were used in the final project.

## Implementation of Bellard's Formula
### Single-Threaded Variant
The simplest and least efficient implementation – performing calculations using a single process and a single thread. In the function, a variable to store the current value of Pi is initialized to 0. Then, in a loop for the specified number of iterations, the value of the current term of the series is added to it. After completing the loop, the resulting sum is divided by 2^6 as provided by the formula, and the resulting value is returned by the function along with the measured time spent on the calculations and information about the algorithm used for systematizing the results. (Function lib_mpmath/bellard/single_threaded/pi_Bellard_ST_mpmath)
```python
def pi_Bellard_ST_mpmath(precision):
    print("Calculating with Bellard formula (mpmath) in single threaded mode (no iteration time measurement)")
    value = mpmath.mpf(0)

    start_time = time.time()
    for i in range(precision):
        print(f"Iteration #{i} calculating")

        value += (-1) ** i / mpmath.mpf(2) ** (10 * i) * (
                (-(mpmath.mpf(2) ** 5) / (4 * i + 1)) -
                (mpmath.mpf(1) / (4 * i + 3)) +
                ((mpmath.mpf(2) ** 8) / (10 * i + 1)) -
                ((mpmath.mpf(2) ** 6) / (10 * i + 3)) -
                ((mpmath.mpf(2) ** 2) / (10 * i + 5)) -
                ((mpmath.mpf(2) ** 2) / (10 * i + 7)) +
                (mpmath.mpf(1) / (10 * i + 9))
        )
        print(f"Iteration #{i} done")

    value /= mpmath.mpf(2) ** 6
    end_time = time.time()

    return (value, end_time - start_time,
            {"algorithm": "Bellard formula, (no iteration time measurement)",
             "mode": "single-threaded",
             "lib": "mpmath"})
```

This algorithm showed the following time results when calculating the digits of Pi (for the mpmath library, DPS denotes the specified precision, Precision is the number of iterations required in the formula to achieve the required precision):
| DPS    | Precision | Calculation time (HH:MM:SS:MMM) |
|--------|-----------|---------------------------------|
| 10001  | 3321      | 00:00:05:534                    |
| 25000  | 8304      | 00:01:10:540                    |
| 50001  | 16608     | 00:08:08:851                    |
| 75000  | 24913     | 00:27:57:365                    |

The results are presented in the form of a graph: 
![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/2698addd-40c0-41bd-9f6d-417cc4bfbbff)


An improved version of this function was also written, which measured the time of each iteration and calculated the accuracy of the result at each iteration **`(lib_mpmath/bellard/single_threaded/pi_Bellard_ST_mpmath_with_info)`**. Based on the data obtained from there **`(results/bellard_single_mpmath_33219_max_min)`**, conclusions can be drawn about the time spent on iterations and the increase in accuracy as the calculations progress:
| Metric       | Min             | Max             | Avg             |
|--------------|-----------------|-----------------|-----------------|
| **Time**     | 0,106005191802978 | 0,208508491516113 | 0,110128259647330 |
| **Growth**   | -1              | 7               | 3,01            |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/94aca6b3-ef6f-4c77-9a8f-8044d95ef511)



Regarding the time spent on calculations, it can be stated that almost all terms were calculated in approximately the same amount of time. This result is expected since the precision (**`DPS`**) for floating-point numbers does not change during the calculations. It should be noted that attempts to set a small value for precision initially and increase it accordingly as the accuracy of the calculated terms grows resulted in the final accuracy matching the initial set precision. Therefore, a correct result can only be obtained if the calculations start with the precision expected from the result.

Regarding the increase in accuracy with the growth of the number of iterations, it is seen that the result gains about 3 digits with each iteration. During the iterations, 17 anomalies were discovered, where the iteration not only did not increase accuracy but also reduced it by 1 digit. However, the next iteration corrected this error, giving an increased increment (6-7 digits). Most likely, this problem is related to the rounding mechanisms used by the mpmath library. Since it does not affect the overall accuracy of the calculations, it can be ignored.

### Multithreaded Variant
To implement multithreading, the standard concurrent library was used. The functions that implement calculations in multithreaded mode are as follows:
```python
def get_Bellard_term_mpmath(i):
    print(f"Iteration #{i} calculating")
    term = (-1) ** i / mpmath.mpf(2) ** (10 * i) * (
            (-(mpmath.mpf(2) ** 5) / (4 * i + 1)) -
            (mpmath.mpf(1) / (4 * i + 3)) +
            ((mpmath.mpf(2) ** 8) / (10 * i + 1)) -
            ((mpmath.mpf(2) ** 6) / (10 * i + 3)) -

            ((mpmath.mpf(2) ** 2) / (10 * i + 5)) -
            ((mpmath.mpf(2) ** 2) / (10 * i + 7)) +
            (mpmath.mpf(1) / (10 * i + 9))
    )
    print(f"Iteration #{i} done")
    return term

def pi_Bellard_MT_mpmath(precision):
    print("Calculating with Bellard formula (mpmath) in multi-threaded mode")
    value = mpmath.mpf(0)

    start_time = time.time()

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(get_Bellard_term_mpmath, i) for i in range(precision)]

        for future in futures:
            value += future.result()

    value /= mpmath.mpf(2) ** 6
    end_time = time.time()

    return (value, end_time - start_time,
            {"algorithm": "Bellard formula",
             "mode": "multi-threaded",
             "lib": "mpmath"})
```

Using **`ThreadPoolExecutor()`**, a thread pool is created. Then, a list of tasks is created, the elements of which are **`Future`** objects — expected results of these tasks. For each task in the **`futures`** list, its completion is awaited using **`future.result()`**, and the result is added to the **`value`** variable. After summing the terms, the result is divided by 2^6, according to Bellard's formula.
However, the results show the following:

| DPS    | Time (ST) | Time (MT)  |
|--------|-----------|------------|
| 10000  | 5.534     | 5.713      |
| 25000  | 70.54     |            |
| 50000  | 488.851   | 523.467    |
| 75000  | 1677.366  |            |
| 100000 | 3766.15   | 4886.333   |
*Here and below, all time measurements are given in seconds

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/741bd931-bc9c-4440-a040-a7412252c218)

According to the tests, the function version using multithreading runs slower than the single-threaded version. This is due to the operation of the GIL (Global Interpreter Lock) in Python, which allows only one thread to execute at a time. Some "heavy" computations can still be accelerated using multithreading if they call C functions that release the GIL. Then, multiple threads can perform computational work simultaneously. These functions can be found in some libraries, including NumPy, and custom C extensions that release the GIL can also be written. We will resort to using multiprocessing.

### Multiprocessing Variant
While the multithreaded approach allows threads to freely pass data to each other through shared memory, using multiprocessing means creating separate independent instances of the program, each running in its own address space. It is more challenging for processes to interact with each other, and this approach is best suited for tasks that can be performed independently. Given the task distribution principle used in the multithreaded function, there is an opportunity to effectively implement the multiprocessing approach:

```python
def pi_Bellard_MP_mpmath(precision):
    print("Calculating with Bellard formula (mpmath) in multi-processed mode")
    value = mpmath.mpf(0)

    start_time = time.time()

    with Pool(processes=cpu_count()) as pool:
        terms = pool.map(get_Bellard_term_mpmath, range(precision))
        value = sum(terms)

    value /= mpmath.mpf(2) ** 6

    end_time = time.time()

    return (value, end_time - start_time,
            {"algorithm": "Bellard formula",
             "mode": "multi-processed",
             "lib": "mpmath"})
```
A process pool is created using the maximum available number of cores on the device. Then, through the **`pool.map`** function, tasks are distributed among the processes in the pool. The tasks are calls to the **`get_Bellard_term_mpmath`** function (the same one used in the multithreading approach). The results are collected by the same main process that distributed the tasks, in the form of a list. The list values are then summed and divided by 2^6, according to the formula. Unlike multithreading, which uses **`ThreadPoolExecutor`**, **`multiprocessing.Pool`** is used here, creating separate processes for parallel task execution. This allows bypassing GIL limitations and effectively using multi-core processors.

Comparative results for the 3 approaches:

| DPS    | Time    |       |       |
|--------|---------|-------|-------|
|        | ST      | MT    | MP    |
| 10000  | 5.534   | 5.713 | 1.398 |
| 25000  | 70.54   |       |       |
| 50000  | 488.851 | 523.467 | 145.471 |
| 75000  | 1677.366|       |       |
| 100000 | 3766.15 | 4886.333 | 1204.125 |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/8d543c76-e7db-44d5-9b5f-4bc1b6ef7e22)
As can be seen, the multiprocessing approach provided a speedup of over 3 times compared to the single-threaded counterpart.

### Using MPI
I had 2 laptops at my disposal, so I decided to try distributing the calculations between them. For this, I used MPI (Message Passing Interface), a programming interface for message passing between processes performing a single task. I set up a cluster consisting of my two devices and ran the calculations on the main one using the following function **`(lib_mpmath/bellard/mpi_using/pi_Bellard_MPI_mpmath)`**:
```python
def pi_Bellard_MPI_mpmath(precision):
    print("Calculating with Bellard formula (mpmath) in MPI mode")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    print(f"Size: {size}")

    sum_value = mpmath.mpf(0)

    start_time = time.time()

    # Calculate the range of k values for each process
    for k in range(rank, precision, size):
        sum_value += get_Bellard_term_mpmath(k)

    # Reduce the sum to the root process
    global_sum = MPI.COMM_WORLD.reduce(sum_value, op=MPI.SUM, root=0)

    if rank == 0:
        pi_value = global_sum / mpmath.mpf(2) ** 6
        end_time = time.time()
        return (pi_value, end_time - start_time,
                {"algorithm": "Bellard formula",
                 "mode": "MPI",
                 "lib": "mpmath"})
    else:
        return None, None, None
```
In this function, MPI is initialized by creating a global communicator, with processes being assigned identifiers. Tasks are then evenly distributed among processes using a loop with a step equal to the number of available logical processors. The main process, which has rank=0, collects the computed terms and sums them. Only the main process has access to this result and performs the final arithmetic operations, returning the result. The other processes return None, and these results are filtered out later.

Результат:
| DPS    | Time                |       |     |     |
|--------|---------------------|-------|-----|-----|
|        | ST                  | MT    | MP  | MPI |
| 10000  | 5,534               | 5,713 | 1,398 | 1,795 |
| 25000  | 70,54               |       |     |     |
| 50000  | 488,851             | 523,467 | 145,471 | 163,358 |
| 75000  | 1677,366            |       |     |     |
| 100000 | 3766,15             | 4886,333 | 1204,125 | 1238,4 |

Despite using greater computational power, the calculations were slightly slower than with the multiprocessing approach. The reason for this is that the computing environment was heterogeneous, meaning the nodes had different capacities, yet the communicator treated them as equal, distributing equal sets of tasks. Consequently, the more powerful node finished its work and was idle while the weaker node continued to compute its assigned volume. To address this issue, the function using MPI was rewritten:
```python
def pi_Bellard_MPI_mpmath_dynamic(precision):
    print("Calculating with Bellard formula (mpmath) in MPI mode (dynamic)")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        # Main process
        print(f"Size: {size}")
        sum_value = mpmath.mpf(0)
        task_index = 0
        start_time = time.time()

        # Sending tasks to auxiliary processes
        for i in range(1, size):
            if task_index < precision:
                comm.send(task_index, dest=i, tag=1)
                task_index += 1

        # Receiving results from auxiliary processes and sending new tasks
        for _ in range(precision):
            result = comm.recv(source=MPI.ANY_SOURCE, tag=2)
            sum_value += result[0]
            sender = result[1]
            if task_index < precision:
                comm.send(task_index, dest=sender, tag=1)
                task_index += 1
            else:
                comm.send(None, dest=sender, tag=0)  # Sending None to stop auxiliary processes

        pi_value = sum_value / mpmath.mpf(2) ** 6
        end_time = time.time()
        return (pi_value, end_time - start_time,
                {"algorithm": "Bellard formula",
                 "mode": "MPI dynamic",
                 "lib": "mpmath"})

    else:
        # Auxiliary processes
        sum_value = mpmath.mpf(0)
        while True:
            task_index = comm.recv(source=0, tag=MPI.ANY_TAG)
            if task_index is None:
                break
            term = get_Bellard_term_mpmath(task_index)
            comm.send((term, rank), dest=0, tag=2)
        return None, None, None
```
The function's operation after initializing the communicator begins with the main process **`(rank==0)`** distributing initial tasks to the auxiliary processes using **`comm.send`**. Then, the main process receives results using **`comm.recv`** and issues new tasks to those processes that have sent their results. This means new tasks are issued as the previous ones are completed. The auxiliary processes **`(rank!=0)`** receive tasks from the main process through **`comm.recv`** and return computed results using **`comm.send`**. When no tasks remain, the main process sends a **`None`** signal to all auxiliary processes to stop.

The main difference in this modified version of the function is that tasks are distributed dynamically. The main process sends a new task to an auxiliary process as soon as it completes the previous one. This allows for better load balancing among processes, especially given the varying power of the available cores in the cluster.

Results for the dynamic version of the function:
| DPS   | Time        |        |        |        |            |
|-------|-------------|--------|--------|--------|------------|
|       | ST          | MT     | MP     | MPI    | MPI dynamic|
| 10000 | 5,534       | 5,713  | 1,398  | 1,795  | 2,688      |
| 25000 | 70,54       |        |        |        |            |
| 50000 | 488,851     | 523,467| 145,471| 163,358| 109,5      |
| 75000 | 1677,366    |        |        |        |            |
| 100000| 3766,15     | 4886,333| 1204,125| 1238,4| 837,849   |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/76e8fbaa-5a46-4564-99c9-ed7c135ce5f9)

From the results, it is evident that with a small number of iterations, the function is slightly slower than the multiprocessing version. However, as the number of iterations increases, the four additional logical cores, even if weaker, accelerate the computation process.

## Implementation of the Chudnovsky Formula
### Single-threaded Version
For the Chudnovsky formula, a single-threaded version of the function was also implemented in two variants. The first single-threaded function for the Chudnovsky formula uses its standard form:
```python
def pi_Chudnovsky_ST_mpmath_no_factorial_with_info(precision):
    print(
        "Calculating with Chudnovsky formula (mpmath) (no factorial) in single threaded mode (with iteration time measurement)")

    with open(CSV_FILE + f"_no_factorial_{str(precision)}.csv", 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Precision", "Accuracy", "Time for iteration"])

        start_time = time.time()

        K, M, L, X, S = 6, 1, 13591409, 1, 13591409
        for k in range(1, precision):
            print(f"Iteration #{k - 1} calculating")
            iteration_start_time = time.time()

            M = (K ** 3 - (K << 4)) * M // k ** 3
            L += 545140134
            X *= -262537412640768000
            S += mpmath.mpf(M * L) / X
            K += 12

            iteration_end_time = time.time()
            print(f"Iteration #{k - 1} done")

            writer.writerow([k, compare_pis(426880 * mpmath.sqrt(10005) / S, mpmath.pi)[0],
                             iteration_end_time - iteration_start_time])

    pi = 426880 * mpmath.sqrt(10005) / S
    end_time = time.time()

    return (pi, end_time - start_time,
            {"algorithm": "Chudnovsky formula (no factorial), (with iteration time measurement)",
             "mode": "single-threaded",
             "lib": "mpmath"})
```

Alternative implementation of the formula does not use factorials:
```python
def pi_Chudnovsky_ST_mpmath_no_factorial(precision):
    print("Calculating with Chudnovsky formula (mpmath) (no factorial) in single threaded mode (no iteration time measurement)")

    start_time = time.time()

    K, M, L, X, S = 6, 1, 13591409, 1, 13591409
    for k in range(1, precision):
        print(f"Iteration #{k} calculating")
        M = (K ** 3 - (K << 4)) * M // k ** 3
        L += 545140134
        X *= -262537412640768000
        S += mpmath.mpf(M * L) / X
        K += 12
    pi = 426880 * mpmath.sqrt(10005) / S

    end_time = time.time()

    return (pi, end_time - start_time,
            {"algorithm": "Chudnovsky formula (no factorial), (no iteration time measurement)",
             "mode": "single-threaded",
             "lib": "mpmath"})
```

Performance comparison of these functions:
| DPS    | Time  | ST (fac) | ST (no fac) |
|--------|-------|----------|-------------|
| 10000  |       | 2,23     | 0,583       |
| 50000  |       | 139,79   | 44,117      |
| 100000 |       | 830,516  | 305,698     |

From this, it is evident that the version without factorials computes terms much faster. Now let's look at the time measurements and the increase in the number of digits at each iteration (functions **`pi_Chudnovsky_ST_mpmath_with_factorial_with_info`** and **`pi_Chudnovsky_ST_mpmath_no_factorial_with_info`** located in **`lib_mpmath/chudnovsky/single_threaded`**:

| Metric       | Min   | Max    | Avg   |
|--------------|-------|--------|-------|
| Growth*      | 10    | 18     | 14,2  |
| Time (no fac)| 0     | 0,111  | 0,043 |
| Time (fac)   | 0,0421| 0,211  | 0,117 |
*The growth is the same for both versions of the function.

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/3738c314-31a0-4d9c-85c6-1452a1d394d3)


From the graph, it is evident that using factorials in the function significantly complicates the calculation of **any** iteration (even the very initial ones), and also has a slightly greater increase in computational complexity compared to the version that does not use factorials.
Therefore, it would logically follow to use the version of the function without using factorials for calculation in multiprocessing and using MPI. However, the problem with this implementation is that each subsequent iteration depends on (uses the value of) the previous one. Thus, the only option for computing with the implementation of the function without factorials is to calculate in a single thread, where each subsequent iteration is computed strictly after the previous one is completed, making parallelization of computations impossible. Consequently, further use of multiprocessing and MPI is possible only based on the version of the function that uses factorials.

### Multiprocessor Version
The following functions were used to calculate the value of Pi using the Chudnovsky formula in multiprocessing:
```python
def get_Chudnovsky_term_mpmath(k):
    print(f"Iteration #{k} calculating")

    factorial_6k = math.factorial(6 * k)
    factorial_k3 = math.factorial(k) ** 3
    factorial_3k = math.factorial(3 * k)

    # Convert constants to Decimal
    C3_OVER_2 = mpmath.sqrt(mpmath.mpf(640320) ** (3*k*2 + 3))

    # Use Decimal for the final high precision calculations
    numerator = (-1) ** k * mpmath.mpf(factorial_6k) * (545140134 * k + 13591409)
    denominator = mpmath.mpf(factorial_k3) * mpmath.mpf(factorial_3k) * C3_OVER_2
    term = numerator / denominator

    print(f"Iteration #{k} done")
    return term

def pi_Chudnovsky_MP_mpmath_with_factorial(precision):
    print("Calculating with Chudnovsky formula (mpmath) (factorial) in multi-processed mode")

    start_time = time.time()

    with Pool(processes=cpu_count()) as pool:
        terms = pool.map(get_Chudnovsky_term_mpmath, range(precision))
        value = sum(terms)

    value *= 12
    value = 1 / value
    end_time = time.time()

    return (value, end_time - start_time,
            {"algorithm": "Chudnovsky formula (factorial)",
             "mode": "multi-processed",
             "lib": "mpmath"})
```
Although these functions are very similar to the multiprocessor approach for the Bellard function, it is worth noting that the calculation of terms using the Bellard formula required computing 7 operations of high-precision division in each iteration (see formula). At the same time, calculations in the Chudnovsky formula are mostly integer operations, with division performed only once per term. Therefore, most of the calculations were performed with the **`int`** type, and only during the division of the numerator by the denominator at the end of the iteration were the values converted to the **`mpmath.mpf`** type. This noticeably sped up the computations compared to an implementation where all operands were immediately converted to the **`mpmath.mpf`** type.
Results:
| DPS   | Time           | ST (fac) | ST (no fac) | MP (fac) |
|-------|----------------|----------|-------------|----------|
| 10000 |                | 2,23     | 0,583       | 0,885    |
| 50000 |                | 139,79   | 44,117      | 22,936   |
| 100000|                | 830,516  | 305,698     | 204,807  |

### Using MPI
Taking into account the experience of calculations for the Bellard formula, the function written for calculations using the Chudnovsky formula with MPI immediately provided for dynamic task distribution:
```python
def pi_Chudnovsky_MPI_mpmath_dynamic(precision):
    print("Calculating with Chudnovsky formula (mpmath) in MPI mode (dynamic)")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        # Main process
        print(f"Size: {size}")
        sum_value = mpmath.mpf(0)
        task_index = 0
        start_time = time.time()

        # Sending tasks to auxiliary processes
        for i in range(1, size):
            if task_index < precision:
                comm.send(task_index, dest=i, tag=1)
                task_index += 1

        # Receiving results from auxiliary processes and sending new tasks
        for _ in range(precision):
            result = comm.recv(source=MPI.ANY_SOURCE, tag=2)
            sum_value += result[0]
            sender = result[1]
            if task_index < precision:
                comm.send(task_index, dest=sender, tag=1)
                task_index += 1
            else:
                comm.send(None, dest=sender, tag=0)  # Sending None to stop auxiliary processes

        pi_value = 1 / (sum_value * 12)
        end_time = time.time()
        return (pi_value, end_time - start_time,
                {"algorithm": "Chudnovsky formula",
                 "mode": "MPI dynamic",
                 "lib": "mpmath"})

    else:
        # Auxiliary processes
        sum_value = mpmath.mpf(0)
        while True:
            task_index = comm.recv(source=0, tag=MPI.ANY_TAG)
            if task_index is None:
                break
            term = get_Chudnovsky_term_mpmath(task_index)
            comm.send((term, rank), dest=0, tag=2)
        return None, None, None
```

Results:
| DPS   | Time           | ST (fac) | ST (no fac) | MP (fac) | MPI dynamic (fac) |
|-------|----------------|----------|-------------|----------|-------------------|
| 10000 |                | 2,23     | 0,583       | 0,885    | 0,647             |
| 50000 |                | 139,79   | 44,117      | 22,936   | 24,692            |
| 100000|                | 830,516  | 305,698     | 204,807  | 156,49            |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/cb82c696-b943-4b94-9c5e-79fb3f180123)

From this, it can be seen that the advantage gained by using MPI is achieved as the number of iterations increases.

## Implementation of the Bellard and Chudnovsky Formulas Using the **`decimal`** Library
### Bellard mpmath VS Bellard decimal
To compare performance when using different types for storing floating-point values, the **`decimal`** library was also used. Apart from replacing the types in the functions from **`mpmath.mpf`** to **`decimal.Decimal`**, no other changes were made. The results are as follows:
Bellard formula
#### mpmath
| DPS    | Time    |          |              |
|--------|---------|----------|--------------|
|        | ST      | MP       | MPI dynamic  |
| 10000  | 5,534   | 1,398    | 2,688        |
| 50000  | 488,851 | 145,471  | 109,5        |
| 100000 | 3766,15 | 1204,125 | 837,849      |

#### decimal
| DPS    | Time     |         |              |
|--------|----------|---------|--------------|
|        | ST       | MP      | MPI dynamic  |
| 10000  | 7,808    | 1,581   | 2,45         |
| 50000  | 269,117  | 44,917  | 53,849       |
| 100000 | 1092,269 | 254,582 | 317,313      |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/fe47f91e-1157-48c5-a556-c2614d03acbb)

From the graph, it can be seen that calculations using the Bellard formula with the **`decimal`** library are faster (for multiprocessing by 370%, for MPI by 160%). The difference in performance may be due to different mechanisms for division and/or exponentiation (as these are the main operations in calculating a term using the Bellard formula). The lower performance gain using MPI may be due to the different data transfer speeds of **`mpmath.mpf`** and **`decimal.Decimal`** objects.

### Chudnovsky mpmath VS Chudnovsky decimal
Для формулы Чудновского также был проведен сравнительный анализ быстродействия при использовании разных библиотек для хранения и обработки промежуточных значений (термов). Результаты:
#### mpmath
| DPS    | Time      |          |        |                    |
|--------|-----------|----------|--------|--------------------|
|        | ST (fac)  | ST (no fac) | MP (fac) | MPI dynamic (fac) |
| 10000  | 2,23      | 0,583    | 0,885  | 0,647              |
| 50000  | 139,79    | 44,117   | 22,936 | 24,692             |
| 100000 | 830,516   | 305,698  | 204,807| 156,49             |

#### decimal
| DPS    | Time       |          |        |                    |
|--------|------------|----------|--------|--------------------|
|        | ST (fac)   | ST (no fac) | MP (fac) | MPI dynamic (fac) |
| 10000  | 32,287     | 1,446    | 3,794  | 1,823              |
| 50000  | 1139,536   | 91,328   | 232,092| 108,927            |
| 100000 | 5332,296   | 539,965  | 1172,324| 540,149           |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/e9609c11-1873-448f-a3d7-9b154cbeae5a)

Отсюда видно, что результаты при использовании библиотеки **`decimal`** для формулы Чудновского хуже, чем при использовании библиотеки **`mpmath`**. При однопоточной реализации без факториала результаты для **`decimal`** хуже на 77%, для мультипроцессорного подхода - на 470%, при использовании MPI - на 345%. С учетом того, что в реализации расчета терма по формуле Чудновского приведение к типу **`mpmath.mpf`**/**`decimal.Decimal`** происходит лишь после всех целочисленных расчетов перед операцией деления числителя на знаменатель, можно утверждать, что библиотека **`decimal`** хуже справляется с делением или умножением сверхбольших чисел.

# Итоги
После проведения большого числа опыта при различных условиях, можно сделать следующие итоги.
## Ожидаемые (нашли подтвеждение):
* Формула Чудновского позволяет добиться требуемой точности намного быстрее, чем формула Беллара, независимо от использованных инструментов, так как имеет больший прирост точности с каждой итерацией (большую сходимость) - среднее 14 против 4.
* Использование многопоточности в Python не дает ускорения вычисления "тяжелых" расчетов, разве что при написании собственных C-расширений, освобождающих GIL, или при использовании библиотек, функции которых выполняют освобождение GIL.
* Методы ускорения расчетов, такие как использование многопроцессорности или создание вычислительного кластера с использованием MPI позволяет проводить расчеты быстрее, хотя зависимость увеличения быстродействия от числа задействованных ядер не является линейной. Так, использование 16 ядер одного устройства при использовании многопроцессорности дало ускорение в 4 раза для формулы Беллара, в 4 раза для формулы Чудновского (при использовании наиболее оптимальных для этих формул библиотек). А использование 16+4 ядер кластера дало ускорение в 3.5 раза для формулы Беллара, 5.3 раза для формулы Чудновского.

## Неочевидные:
* Время, затраченное на расчеты по формуле Беллара не меняется за 10 тысяч итераций и составляет приблизительно 0.11 секунды на итерацию (без учета возможного распараллеливания), в то время как время на расчет терма по формуле Чудновского растет с каждой итерацией (приблизительно от 0 до 0.1 секунды за 10 тысяч итераций при расчете без факториала, от 0.05 до 0.2 при расчете с использованием факториала). Это означает, что при тех-же вводных данных (библиотека, вид формулы в коде) формула Беллара может всё-же работать быстрее, чем формула Чудновского. Данная гипотеза требует дальнейшего изучения.
* Как оказалось, скорость вычисления во многом зависит от используемой библиотеки для работы с числами сверхвысокой точности. Более того, в разных ситуациях разные библиотеки показали себя по-разному. Так, для использованной реализации формулы Беллара лучше подходит тип **`decimal.Decimal`**, в то время как для формулы Чудновского тип **`mpmath.mpf`** показал себя лучше. Это означает, что имеет смысл продолжать поиски оптимальных для каждой формулы библиотек, или-же попытаться написать свою собственную библиотеку, специализированную под задачу, с использованием языков более низкого уровня (например, C).
* Гетерогенность в организации кластера оказала значительное влияние на реализацию функции, которая корректно бы распределяла задачи между ядрами разной мощности. Сам процесс динамической выдачи задач (по принципу "Портфель задач") является более затратным, чем равномерное распределение всех задач между всеми доступными ядрами без учета различий в вычислительной способности. Это следует учитывать при создании вычислительного кластера.

***
# Послесловие
_Весь приведенный код доступен в репозитории. Все результаты находятся в папке `results`, как необработанные (в формате csv), так и прошедшие обработку с приведением к визуально комфортному виду и созданием графиков средствами Excel._