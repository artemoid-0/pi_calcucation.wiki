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

Данный алгоритм дал следующие результаты по времени для поиска знаков числа Пи (для библиотеки mpmath, DPS указывает настроенную точность, Precision указывает на требуемое количество итераций в формуле для результата заданной точности):
| DPS    | Precision | Calculation time (HH:MM:SS:MMM) |
|--------|-----------|---------------------------------|
| 10001  | 3321      | 00:00:05:534                    |
| 25000  | 8304      | 00:01:10:540                    |
| 50001  | 16608     | 00:08:08:851                    |
| 75000  | 24913     | 00:27:57:365                    |

Результаты, поданные в виде графика:
![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/2698addd-40c0-41bd-9f6d-417cc4bfbbff)

Также, была написана дополненная версия этой функции, которая замеряла время каждой итерации и на каждой итерации вычисляла точность полученного результата **`(lib_mpmath/bellard/single_threaded/pi_Bellard_ST_mpmath_with_info)`**. Согласно полученным оттуда данным **`(results/bellard_single_mpmath_33219_max_min)`** можно сделать выводы касательно затрат времени на итерации и прироста точности по мере вычисления:
| Metric       | Min             | Max             | Avg             |
|--------------|-----------------|-----------------|-----------------|
| **Time**     | 0,106005191802978 | 0,208508491516113 | 0,110128259647330 |
| **Growth**   | -1              | 7               | 3,01            |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/94aca6b3-ef6f-4c77-9a8f-8044d95ef511)


Касательно времени, потраченном на расчеты, можно утверждать, что практически все термы были посчитаны за приблизительно одинаковое время. Такой результат ожидаем, ведь точность (**`DPS`**) для чисел с плавающей точкой не меняется по ходу расчетов. Следует заметить, что попытки установить в качестве точности малое значение, а по мере расчетов увеличивать его соответственно приросту точности полученных термов привели к тому, что точность конечного результата соответствовала точности, установленной в качестве начальной. Поэтому корректный результат может быть получен только при условии, что в расчетах с самого начала была задана точность, которая ожидается от результата.

Касательно прироста точности по мере роста числа итераций, видно, что результат получает около 3 знаков при каждой итерации. По ходу итераций, было обнаружено 17 аномалий, которая выявлялась в том, что данная итерация не только не давала прироста точности, а еще и убавляла её на 1 знак. Тем не менее, следующая итерация исправляла данную ошибку, давая увеличенный прирост (6-7 знаков). Скорее всего, данная проблема связана с механизмами округления, которые использует библиотека mpmath. Так как на общую точность вычислений она не влияет, её можно игнорировать.

### Многопоточный вариант
Для реализации многопоточности была использована стандартная библиотека concurrent. Функции, реализующая расчеты в многопоточном режиме, имеют вид:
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

Здесь с использованием **`ThreadPoolExecutor()`** создается пул потоков. Далее создается список задач, элементами которого являются объекты **`Future`** - ожидаемые результаты выполнения этих задач. Для каждой задачи в списке **`futures`** дожидается ее выполнения с помощью **`future.result()`**, и результат добавляется к переменной **`value`**. После завершения подсчета суммы термов выполняется её деление на 2^6, в соответствии с формулой Беллара.
Однако, результаты выполнения показывают следующее:
| DPS    | Time (ST) | Time (MT)  |
|--------|-----------|------------|
| 10000  | 5.534     | 5.713      |
| 25000  | 70.54     |            |
| 50000  | 488.851   | 523.467    |
| 75000  | 1677.366  |            |
| 100000 | 3766.15   | 4886.333   |
*Тут и далее, все замеры времени поданы в секундах

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/741bd931-bc9c-4440-a040-a7412252c218)

Согласно тестам, версия функции, которая использует многопоточность, выполняется медленнее, чем однопоточная версия. Это связанно с работой GIL (Global Interpreter Lock) в Python, который одновременно позволяет выполнятся только одному потоку. Некоторые "тяжелые" вычисления всё-же можно ускорить, используя многопоточность, если они вызывают функции C, освобождающие GIL. Тогда вычислительную работу смогут выполнять сразу несколько потоков. Данные функции можно найти в некоторых библиотеках, в том числе NumPy, а также писать собственные C-расширения, освобождающие GIL. Мы же прибегнем к использованию многопроцессорности.

### Многопроцессорный вариант
В то время как многопоточный подход позволяет потокам свободно передавать друг-другу данные через общую память, использование многопроцессорности означает создание отдельных независимых экземпляров программы, каждый из которых выполняется в своем адресном пространстве. Процессам тяжелее взаимодействовать между собой, и такой подход лучше всего подходит для задач, которые способны выполняться независимо. Учитывая принцип распределения задач, который был использован в функции с многопоточным подходом, есть возможность эффективно реализовать многопроцессорный подход:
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
Здесь создается пул процессов, используя максимальное доступное число ядер на устройстве. Далее через функцию **`pool.map`** задачи распределяются между процессами в пуле. Задачи являют собой вызов функции **`get_Bellard_term_mpmath`** (той же, что была использована при многопоточном подходе). Результаты собираются тем же главным процессом, что и раздавал задачи, в виде списка. Значения списка в дальнейшем суммируются и делятся на 2^6, в соответствии с формулой. В отличие от многопоточности, где используется **`ThreadPoolExecutor`**, здесь используется **`multiprocessing.Pool`**, который создает отдельные процессы для параллельного выполнения задач. Это позволяет обойти ограничения GIL и эффективно использовать многоядерные процессоры.
Сравнительные результаты для 3 подходов:
| DPS    | Time    |       |       |
|--------|---------|-------|-------|
|        | ST      | MT    | MP    |
| 10000  | 5.534   | 5.713 | 1.398 |
| 25000  | 70.54   |       |       |
| 50000  | 488.851 | 523.467 | 145.471 |
| 75000  | 1677.366|       |       |
| 100000 | 3766.15 | 4886.333 | 1204.125 |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/8d543c76-e7db-44d5-9b5f-4bc1b6ef7e22)
Как видно, мультипроцессорный подход обеспечил ускорение вычислений более чем в 3 раза по сравнению с однопоточным аналогом.

### Использование MPI
В моём распоряжении было 2 ноутбука, поэтому я решил попробовать распределить вычисления между ними. Для этого я использовал MPI (Message Passing Interface) - программного интерфейса обмена сообщениями между процессами, выполняющими одну задачу. Я настроил кластер, состоящий из двух моих устройств, и на главном из них запустил вычисления при помощи следующей функции **`(lib_mpmath/bellard/mpi_using/pi_Bellard_MPI_mpmath)`**:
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
В данной функции инициализируется MPI путем создания глобального коммуникатора, процессам при этом присваиваются идентификаторы. Далее задачи равномерно распределяются между процессами с использованием цикла с шагом, равным числу доступных логических процессоров. Затем главный процесс, имеющий rank=0, собирает вычисленные термы и суммирует их. Только главный процесс имеет доступ к этому результату, он же производит финальные арифметические операции и возвращает результат. Остальные же процессы возвращают None, в дальнейшем эти результаты отфильтровываются.
Результат:
| DPS    | Time                |       |     |     |
|--------|---------------------|-------|-----|-----|
|        | ST                  | MT    | MP  | MPI |
| 10000  | 5,534               | 5,713 | 1,398 | 1,795 |
| 25000  | 70,54               |       |     |     |
| 50000  | 488,851             | 523,467 | 145,471 | 163,358 |
| 75000  | 1677,366            |       |     |     |
| 100000 | 3766,15             | 4886,333 | 1204,125 | 1238,4 |

Несмотря на использование бОльших мощностей, расчеты производились чуть медленнее, чем при использовании многопроцессорного подхода. Этому есть объяснение: среда расчетов была гетерогенной, то-есть узлы имели разные мощности, при этом коммуникатор воспринимал их как равные, раздавая одинаковых наборы задач. Таким образом, более мощный узел уже завершил свою работу и находился в простое, пока более слабый узел продолжал вычислять положенный ему объем. Для исправления данной проблемы, функция с использованием MPI была переписана:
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
Работа функции после инициализации коммуникатора начинается с раздачи главным процессом **`(rank==0)`** стартовых задач вспомогательным процессам с использованием **`comm.send`**, далее главный процесс получает результаты с использованием **`comm.recv`** и выдает новые задачи тем процессам, которые прислали свои результаты, то-есть выдача новых задач происходит по мере выполнения предыдущих. Вспомогательные процессы **`(rank!=0)`** тем временем получают задачи от главного процесса через **`comm.recv`** и возвращают вычисленные результаты с использованием **`comm.send`**. Когда задач не остается - главный процесс рассылает всем вспомогательным процессам сигнал **`None`** для остановки.

Основное отличие этой модифицированной версии функции в том, что задачи распределяются динамически. Главный процесс отправляет новую задачу вспомогательному процессу, как только тот завершает предыдущую. Это позволяет лучше балансировать нагрузку между процессами, особенно с учетом разной мощности доступных в кластере ядер.

Результаты для динамической версии функции:
| DPS   | Time        |        |        |        |            |
|-------|-------------|--------|--------|--------|------------|
|       | ST          | MT     | MP     | MPI    | MPI dynamic|
| 10000 | 5,534       | 5,713  | 1,398  | 1,795  | 2,688      |
| 25000 | 70,54       |        |        |        |            |
| 50000 | 488,851     | 523,467| 145,471| 163,358| 109,5      |
| 75000 | 1677,366    |        |        |        |            |
| 100000| 3766,15     | 4886,333| 1204,125| 1238,4| 837,849   |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/76e8fbaa-5a46-4564-99c9-ed7c135ce5f9)

По результатам видно, что на небольшом количестве итераций функция немного медленнее, чем многопроцессорная версия, но с увеличением числа итераций 4 дополнительных логических ядер, пускай даже более слабых, ускоряют процесс вычислений.

## Реализация формулы Чудновского
### Однопоточный вариант
Для формулы Чудновского также была реализована однопоточная версия функции, но в двух экземплярах. Первая однопоточная функция для формулы Чудновского использует её стандартный вид:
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

Альтернативная реализация формулы не использует факториал:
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

Сравнение быстродействия данных функций:
| DPS    | Time  | ST (fac) | ST (no fac) |
|--------|-------|----------|-------------|
| 10000  |       | 2,23     | 0,583       |
| 50000  |       | 139,79   | 44,117      |
| 100000 |       | 830,516  | 305,698     |

Отсюда видно, что версия без факториала вычисляет термы намного быстрее. Теперь посмотрим на результаты замеров времени и прироста числа знаков на каждой итерации (функции **`pi_Chudnovsky_ST_mpmath_with_factorial_with_info`** и **`pi_Chudnovsky_ST_mpmath_no_factorial_with_info`** по пути **`lib_mpmath/chudnovsky/single_threaded`**:

| Metric       | Min   | Max    | Avg   |
|--------------|-------|--------|-------|
| Growth*      | 10    | 18     | 14,2  |
| Time (no fac)| 0     | 0,111  | 0,043 |
| Time (fac)   | 0,0421| 0,211  | 0,117 |
*Прирост одинаковый для обоих версий функции

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/3738c314-31a0-4d9c-85c6-1452a1d394d3)


Из графика видно, что использование факториала в функции значительно усложняет расчет **любой** итерации (даже самых начальных), а также имеет чуть больший прирост сложности вычисления по сравнению с версией, не использующей факториал.
Отсюда логично было бы предположить дальнейшее использование версии функции без использования факториала для расчета в многопроцессорности и с использованием MPI, но проблема данной реализации в том, что каждая следующая итерация зависит от (использует значение) предыдущей. Таким образом, единственный вариант вычисления с использованием реализации функции без факториала - расчет в одном потоке, где каждая следующая итерация вычисляется строго после завершения вычисления предыдущей, что делает невозможным распараллеливание вычислений. Следовательно, дальнейшее использование многопроцессорности и MPI возможно только отталкиваясь от версии функции, использующей факториал.

### Многопроцессорный вариант
Следующие функции были использованы для вычисления значения Пи по формуле Чудновского в многопроцессорности:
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
Хотя данные функции очень похожи на многопроцессорный подход для функции Беллара, здесь следует отметить то, что расчет термов по формуле Беллара требовал на каждой итерации вычислять по 7 операций сверхточного деления (см. формулу). В то же время расчеты в формуле Чудновского являются по большей части целочисленными, а деление выполняется только одно для каждого терма. Поэтому большая часть расчетов проводилась с типом **`int`**, и лишь при делении числителя на знаменатель в конце итерации значения приводились к типу **`mpmath.mpf`**. Это ощутимо ускорило вычисления по сравнению с реализацией, где все операнды сразу приводились к типу **`mpmath.mpf`**.
Результаты:
| DPS   | Time           | ST (fac) | ST (no fac) | MP (fac) |
|-------|----------------|----------|-------------|----------|
| 10000 |                | 2,23     | 0,583       | 0,885    |
| 50000 |                | 139,79   | 44,117      | 22,936   |
| 100000|                | 830,516  | 305,698     | 204,807  |

### Использование MPI
С учетом опыта расчетов для формулы Беллара, в функции, написанной для расчетов по формуле Чудновского с использованием MPI, было сразу предусмотрено динамическое распределение задач:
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

Результаты:
| DPS   | Time           | ST (fac) | ST (no fac) | MP (fac) | MPI dynamic (fac) |
|-------|----------------|----------|-------------|----------|-------------------|
| 10000 |                | 2,23     | 0,583       | 0,885    | 0,647             |
| 50000 |                | 139,79   | 44,117      | 22,936   | 24,692            |
| 100000|                | 830,516  | 305,698     | 204,807  | 156,49            |

![image](https://github.com/artemoid-0/pi_calcucation/assets/115149070/cb82c696-b943-4b94-9c5e-79fb3f180123)

Отсюда видно, что выигрыш, получаемый при использовании MPI, достигается при увеличении числа итераций.

## Реализация формул Беллара и Чудновского с использованием библиотеки **`decimal`**
### Беллар mpmath VS Беллар decimal
Для сравнения быстродействия при использовании разных типов для хранения значений с плавающей точкой, была также использована библиотека **`decimal`**. Кроме замены типов в функциях с **`mpmath.mpf`** на **`decimal.Decimal`**, никаких изменений не вносилось. Результаты:
Формула Беллара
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

Из графика видно, что расчеты по формуле Беллара с использованием библиотеки **`decimal`** выполняются быстрее (для мультипроцессорности - на 370%, для MPI - на 160%). Разница в быстродействии может быть обусловлена разными механизмами деления и/или возведения в степень (так как это основные операции в расчете терма по формуле Беллара). Более низкий прирост быстродействия с использованием MPI может быть обусловлен разной скоростью передачи данных в виде объектов **`mpmath.mpf`** и **`decimal.Decimal`**.

### Чудновский mpmath VS Чудновский decimal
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